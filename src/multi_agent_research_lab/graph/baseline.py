"""Single-agent baseline: one LLM call, no search, no analysis pass.

This is the comparison point for the multi-agent workflow (`graph/workflow.py`). Kept
deliberately minimal per `docs/lab_guide.md` Milestone 1 and the notebook's
`run_single_agent` reference design.
"""

from __future__ import annotations

from multi_agent_research_lab.core.schemas import AgentName, AgentResult, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.services.llm_client import LLMClient, get_llm_client

_SYSTEM_PROMPT = (
    "You are a helpful research assistant. Answer the request directly and concisely in under "
    "350 words, using only your own knowledge. You have no search tool and no other agents to "
    "delegate to, so do not claim to have consulted external sources."
)


def run_single_agent(query_text: str, llm_client: LLMClient | None = None) -> ResearchState:
    """Baseline: a single LLM call answers the query directly, without search or analysis."""

    llm_client = llm_client or get_llm_client()
    state = ResearchState(request=ResearchQuery(query=query_text))

    response = llm_client.complete(_SYSTEM_PROMPT, query_text)
    state.final_answer = response.content
    state.agent_results.append(
        AgentResult(
            agent=AgentName.SINGLE_AGENT,
            content=response.content,
            metadata={
                "input_tokens": response.input_tokens,
                "output_tokens": response.output_tokens,
                "cost_usd": response.cost_usd,
            },
        )
    )
    state.record_route("single_agent")
    state.add_trace_event("single_agent.done", {})
    return state
