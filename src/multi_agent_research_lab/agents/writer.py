"""Writer agent."""

from __future__ import annotations

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient, get_llm_client

_SYSTEM_PROMPT_TEMPLATE = (
    "You are the writer in a research pipeline. Write a clear 450-word synthesis of the "
    "analysis for an audience of {audience}. Do not invent facts that are not present in the "
    "context; the Key Findings and Sources sections below are appended separately and already "
    "carry citations, so focus on framing and connecting the ideas."
)

_NO_EVIDENCE_SYSTEM_PROMPT = (
    "You are the writer in a research pipeline. No sources could be retrieved for this query. "
    "Write an honest, short note explaining that no substantive answer can be produced without "
    "evidence, and suggest the user rephrase the query or enable a live web-search tool."
)


class WriterAgent(BaseAgent):
    """Produces final answer from research and analysis notes."""

    name = "writer"

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self.llm_client = llm_client or get_llm_client()

    def run(self, state: ResearchState) -> ResearchState:
        """Populate `state.final_answer`."""

        if not state.sources:
            response = self.llm_client.complete(_NO_EVIDENCE_SYSTEM_PROMPT, state.request.query)
            state.final_answer = response.content
            state.agent_results.append(
                AgentResult(
                    agent=AgentName.WRITER,
                    content=state.final_answer,
                    metadata={"citation_count": 0, "degraded": True},
                )
            )
            state.add_trace_event("writer.done", {"degraded": True, "citation_count": 0})
            return state

        context = state.analysis_notes or state.research_notes or ""
        degraded = state.analysis_notes is None
        system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(audience=state.request.audience)
        response = self.llm_client.complete(system_prompt, context)

        findings = "\n".join(
            f"[{idx}] {doc.snippet}" for idx, doc in enumerate(state.sources, start=1)
        )
        citations = "\n".join(
            f"[{idx}] {doc.title}" + (f" ({doc.url})" if doc.url else " (offline corpus)")
            for idx, doc in enumerate(state.sources, start=1)
        )

        parts = [response.content, "\n## Key Findings\n" + findings, "\n## Sources\n" + citations]
        if degraded:
            parts.insert(
                1,
                "\n_Note: the analysis step could not complete, so this answer is written "
                "directly from raw research notes without a dedicated analysis pass._",
            )
        state.final_answer = "\n".join(parts)

        state.agent_results.append(
            AgentResult(
                agent=AgentName.WRITER,
                content=state.final_answer,
                metadata={
                    "citation_count": len(state.sources),
                    "degraded": degraded,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "cost_usd": response.cost_usd,
                },
            )
        )
        state.add_trace_event(
            "writer.done", {"degraded": degraded, "citation_count": len(state.sources)}
        )
        return state
