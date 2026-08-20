"""Analyst agent."""

from __future__ import annotations

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient, get_llm_client

_SYSTEM_PROMPT = (
    "You are the analyst in a research pipeline. Extract the key claims from the supplied "
    "research notes and sources, compare viewpoints where they differ, and flag any evidence "
    "that looks weak, synthetic, or unsupported. Write a 220-word analysis."
)


class AnalystAgent(BaseAgent):
    """Turns research notes into structured insights."""

    name = "analyst"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or get_llm_client()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.analysis_notes`."""

        if not state.sources:
            state.errors.append("analyst: no sources available to analyze")
            state.add_trace_event("analyst.skipped", {"reason": "no_sources"})
            return state

        user_prompt = state.research_notes or "\n".join(
            f"- [{idx}] {doc.title}: {doc.snippet}" for idx, doc in enumerate(state.sources, 1)
        )
        response = self.llm_client.complete(_SYSTEM_PROMPT, user_prompt)

        synthetic_titles = [
            f"[{idx}] {doc.title}"
            for idx, doc in enumerate(state.sources, start=1)
            if doc.metadata.get("is_synthetic")
        ]
        evidence_note = (
            f"\n\nEvidence quality note: sources {', '.join(synthetic_titles)} are synthetic "
            "benchmark material and must not be presented as real publications."
            if synthetic_titles
            else ""
        )

        state.analysis_notes = response.content + evidence_note
        state.agent_results.append(
            AgentResult(
                agent=AgentName.ANALYST,
                content=state.analysis_notes,
                metadata={
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                    "synthetic_sources_flagged": len(synthetic_titles),
                },
            )
        )
        state.add_trace_event("analyst.done", {"synthetic_sources_flagged": len(synthetic_titles)})
        return state
