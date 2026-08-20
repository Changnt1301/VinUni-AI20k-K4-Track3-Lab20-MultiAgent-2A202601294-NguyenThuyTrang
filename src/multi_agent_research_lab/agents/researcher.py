"""Researcher agent."""

from __future__ import annotations

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.search_client import SearchClient, get_search_client


class ResearcherAgent(BaseAgent):
    """Collects sources and creates concise research notes."""

    name = "researcher"

    def __init__(self, search_client: SearchClient | None = None) -> None:
        self.search_client = search_client or get_search_client()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.sources` and `state.research_notes`."""

        docs = self.search_client.search(state.request.query, max_results=state.request.max_sources)

        if not docs:
            state.errors.append(
                f"researcher: no offline sources matched query {state.request.query!r}"
            )
            state.add_trace_event("researcher.no_sources", {"query": state.request.query})
            return state

        state.sources = docs
        state.research_notes = "\n".join(
            f"- [{idx}] {doc.title}: {doc.snippet}" for idx, doc in enumerate(docs, start=1)
        )
        state.agent_results.append(
            AgentResult(
                agent=AgentName.RESEARCHER,
                content=state.research_notes,
                metadata={"num_sources": len(docs)},
            )
        )
        state.add_trace_event(
            "researcher.done",
            {"num_sources": len(docs), "titles": [d.title for d in docs]},
        )
        return state
