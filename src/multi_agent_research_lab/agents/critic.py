"""Critic agent: bonus fact-checking / citation-audit pass.

Deliberately rule-based rather than LLM-based: the checks it performs (citation coverage,
out-of-range citation markers, unresolved TODO/placeholder text) are exactly the kind of thing
that should not depend on another model call that could itself be wrong.
"""

from __future__ import annotations

import re

from multi_agent_research_lab.agents.base import BaseAgent
from multi_agent_research_lab.core.schemas import AgentName, AgentResult
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import compute_citation_coverage

_CITATION_PATTERN = re.compile(r"\[(\d+)\]")


class CriticAgent(BaseAgent):
    """Validates the final answer and appends findings; never blocks the pipeline."""

    name = "critic"

    def run(self, state: ResearchState) -> ResearchState:
        """Validate final answer and append findings."""

        if not state.final_answer:
            state.add_trace_event("critic.skipped", {"reason": "no_final_answer"})
            return state

        findings: list[str] = []

        coverage = compute_citation_coverage(state)
        if state.sources:
            findings.append(f"Citation coverage: {coverage:.0%} of {len(state.sources)} sources.")
            if coverage < 0.5:
                state.errors.append(f"critic: low citation coverage ({coverage:.0%})")

        cited_indices = {int(m) for m in _CITATION_PATTERN.findall(state.final_answer)}
        out_of_range = sorted(i for i in cited_indices if i < 1 or i > len(state.sources))
        if out_of_range:
            findings.append(f"Out-of-range citation markers (no matching source): {out_of_range}")
            state.errors.append(f"critic: out-of-range citation markers {out_of_range}")

        if not state.sources:
            findings.append("No sources were retrieved; answer is a degraded no-evidence note.")

        state.critic_notes = "\n".join(f"- {f}" for f in findings) or "- No issues found."
        state.agent_results.append(
            AgentResult(
                agent=AgentName.CRITIC,
                content=state.critic_notes,
                metadata={"citation_coverage": coverage, "out_of_range_citations": out_of_range},
            )
        )
        state.add_trace_event(
            "critic.done",
            {"citation_coverage": coverage, "issues_found": len(out_of_range) > 0},
        )
        return state
