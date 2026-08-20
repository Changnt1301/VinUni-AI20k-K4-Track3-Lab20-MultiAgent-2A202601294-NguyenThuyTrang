"""LangGraph workflow.

Keep orchestration here; keep agent internals in `agents/`.

The graph state is a small TypedDict wrapping the single `ResearchState` object
(`{"research_state": ResearchState}`). Each node fully replaces that one key with the mutated
state it received, rather than relying on LangGraph's per-field reducers -- this sidesteps any
merge/append subtlety for a Pydantic object with plain (non-Annotated) list fields and keeps the
mutation model identical to the plain-Python loop used in
`notebooks/demo_multi_agent_walkthrough.ipynb`.

Graph shape (supervisor as the hub, workers always return to it):

    START -> supervisor -[conditional]-> researcher -> supervisor
                        -[conditional]-> analyst    -> supervisor
                        -[conditional]-> writer      -> supervisor
                        -[conditional]-> critic      -> supervisor
                        -[conditional]-> END
"""

from __future__ import annotations

import logging
from typing import TypedDict

from langgraph.graph import END, StateGraph

from multi_agent_research_lab.agents.analyst import AnalystAgent
from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.agents.critic import CriticAgent
from multi_agent_research_lab.agents.researcher import ResearcherAgent
from multi_agent_research_lab.agents.supervisor import SupervisorAgent
from multi_agent_research_lab.agents.writer import WriterAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.observability.tracing import trace_span

logger = logging.getLogger(__name__)


class GraphState(TypedDict):
    research_state: ResearchState


def _node(agent: BaseAgent):
    """Wrap an agent as a graph node: run it, and turn a hard failure into a logged error
    on shared state instead of crashing the whole graph (retry/fallback lives in the
    supervisor's routing policy, which reacts to `state.errors`/missing output fields)."""

    def _run(graph_state: GraphState) -> GraphState:
        state = graph_state["research_state"]
        with trace_span(f"agent.{agent.name}", {"iteration": state.iteration}) as span:
            try:
                state = agent.run(state)
            except AgentExecutionError as exc:
                state.errors.append(f"{agent.name}: {exc}")
                state.add_trace_event(f"{agent.name}.failed", {"error": str(exc)})
            span["attributes"]["route_history_len"] = len(state.route_history)
        state.add_trace_event(f"{agent.name}.span", {"duration_seconds": span["duration_seconds"]})
        return {"research_state": state}

    return _run


def _route_after_supervisor(graph_state: GraphState) -> str:
    state = graph_state["research_state"]
    next_route = state.route_history[-1] if state.route_history else "done"
    return END if next_route == "done" else next_route


class MultiAgentWorkflow:
    """Builds and runs the multi-agent graph."""

    def __init__(self) -> None:
        self._compiled = None

    def build(self) -> object:
        """Create and compile the LangGraph graph."""

        graph = StateGraph(GraphState)

        graph.add_node("supervisor", _node(SupervisorAgent()))
        graph.add_node("researcher", _node(ResearcherAgent()))
        graph.add_node("analyst", _node(AnalystAgent()))
        graph.add_node("writer", _node(WriterAgent()))
        graph.add_node("critic", _node(CriticAgent()))

        graph.set_entry_point("supervisor")
        graph.add_conditional_edges(
            "supervisor",
            _route_after_supervisor,
            {
                "researcher": "researcher",
                "analyst": "analyst",
                "writer": "writer",
                "critic": "critic",
                END: END,
            },
        )
        for worker in ("researcher", "analyst", "writer", "critic"):
            graph.add_edge(worker, "supervisor")

        self._compiled = graph.compile()
        return self._compiled

    def run(self, state: ResearchState) -> ResearchState:
        """Execute the graph and return final state."""

        if self._compiled is None:
            self.build()

        settings = get_settings()
        # Each iteration is (supervisor -> worker), so 2 graph steps per iteration plus a
        # safety margin; this is a belt-and-suspenders cap on top of the supervisor's own
        # max_iterations guardrail.
        recursion_limit = max(25, settings.max_iterations * 3)

        result = self._compiled.invoke(  # type: ignore[union-attr]
            {"research_state": state}, config={"recursion_limit": recursion_limit}
        )
        return result["research_state"]
