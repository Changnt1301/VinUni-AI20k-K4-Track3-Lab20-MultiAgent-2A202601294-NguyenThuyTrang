"""Supervisor / router.

Routing policy (see docs/design_template.md for the rationale):

1. Hard stop if `max_iterations` is reached (guardrail against infinite loops).
2. Missing `sources`      -> researcher
3. Missing `analysis_notes` -> analyst
4. Missing `final_answer`   -> writer
5. Critic enabled and not yet run -> critic
6. Otherwise -> done

Retry/fallback: if a stage (researcher/analyst/writer) has already been attempted
`max_retries_per_step` times in a row and still hasn't produced its expected output (e.g. the
offline corpus has no matching topic, or the LLM call kept failing), the supervisor stops
retrying that stage:

- researcher/analyst exceeding budget -> forced forward to `writer`, which knows how to write a
  degraded-but-honest answer from whatever partial state exists (see `agents/writer.py`).
- writer itself exceeding budget (e.g. the LLM provider is down) -> supervisor writes a
  deterministic, LLM-free fallback answer directly and stops. This is the last line of defense:
  it cannot itself fail, guaranteeing the workflow always terminates in finitely many steps.
"""

from __future__ import annotations

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.schemas import AgentName
from multi_agent_research_lab.core.state import ResearchState

_RETRYABLE_STAGES = {"researcher", "analyst", "writer"}


def _trailing_run_length(route_history: list[str], route: str) -> int:
    """Count how many times `route` occurs at the tail of route_history, consecutively."""

    count = 0
    for entry in reversed(route_history):
        if entry != route:
            break
        count += 1
    return count


def _current_stage(state: ResearchState, enable_critic: bool) -> str:
    # Check final_answer first: once it exists (even via a degraded fallback), later stages
    # should never fall back to re-attempting an earlier one just because e.g. `sources` is
    # still empty -- that would ping-pong between researcher and writer forever.
    if state.final_answer:
        if enable_critic and not state.has_run(AgentName.CRITIC):
            return "critic"
        return "done"
    if not state.sources:
        return "researcher"
    if not state.analysis_notes:
        return "analyst"
    return "writer"


class SupervisorAgent(BaseAgent):
    """Decides which worker should run next and when to stop."""

    name = "supervisor"

    def run(self, state: ResearchState) -> ResearchState:
        """Decide the next route, record it, and flag terminal guardrail conditions."""

        settings = get_settings()

        if state.iteration >= settings.max_iterations:
            state.errors.append(
                f"supervisor: max_iterations={settings.max_iterations} reached; stopping"
            )
            state.record_route("done")
            state.add_trace_event("supervisor.route", {"next": "done", "reason": "max_iterations"})
            return state

        stage = _current_stage(state, settings.enable_critic)
        next_route = stage
        reason = "normal"
        if stage in _RETRYABLE_STAGES:
            attempts = _trailing_run_length(state.route_history, stage)
            if attempts >= settings.max_retries_per_step:
                if stage == "writer":
                    # Terminal fallback: deterministic, cannot itself fail or loop.
                    state.final_answer = (
                        "This request could not be completed. The writer stage failed "
                        f"{attempts} time(s) in a row (see state.errors for details). Returning "
                        "a deterministic fallback notice instead of retrying indefinitely."
                    )
                    state.errors.append(
                        f"supervisor: 'writer' exceeded retry budget "
                        f"({attempts}/{settings.max_retries_per_step}); used deterministic "
                        "fallback answer"
                    )
                    next_route = "done"
                    reason = "writer_retry_budget_exceeded_fallback"
                else:
                    state.errors.append(
                        f"supervisor: '{stage}' exceeded retry budget "
                        f"({attempts}/{settings.max_retries_per_step}); degrading to writer"
                    )
                    next_route = "writer"
                    reason = "retry_budget_exceeded"

        state.record_route(next_route)
        state.add_trace_event("supervisor.route", {"next": next_route, "reason": reason})
        return state
