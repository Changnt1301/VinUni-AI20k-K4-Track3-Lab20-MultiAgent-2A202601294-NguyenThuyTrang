"""Benchmark report rendering."""

from __future__ import annotations

from multi_agent_research_lab.core.schemas import BenchmarkMetrics


def render_markdown_report(
    metrics: list[BenchmarkMetrics], trace_links: dict[str, str] | None = None
) -> str:
    """Render benchmark metrics to markdown: a comparison table plus a short auto-analysis.

    `trace_links` optionally maps a run_name to a path/URL of its exported trace, added as a
    "Trace" column so the report is directly clickable to raw execution traces.
    """

    trace_links = trace_links or {}
    has_traces = bool(trace_links)

    header = "| Run | Latency (s) | Cost (USD) | Quality | Citation cov. | Failure rate | Notes |"
    sep = "|---|---:|---:|---:|---:|---:|---|"
    if has_traces:
        header += " Trace |"
        sep += "---|"

    lines = ["# Benchmark Report", "", header, sep]
    for item in metrics:
        cost = "" if item.estimated_cost_usd is None else f"{item.estimated_cost_usd:.4f}"
        quality = "" if item.quality_score is None else f"{item.quality_score:.1f}"
        citation = "" if item.citation_coverage is None else f"{item.citation_coverage:.0%}"
        failure = "" if item.failure_rate is None else f"{item.failure_rate:.0%}"
        row = (
            f"| {item.run_name} | {item.latency_seconds:.2f} | {cost} | {quality} "
            f"| {citation} | {failure} | {item.notes} |"
        )
        if has_traces:
            link = trace_links.get(item.run_name, "")
            row += f" {f'[trace]({link})' if link else ''} |"
        lines.append(row)

    lines.append("")
    lines.append(_render_analysis(metrics))
    return "\n".join(lines) + "\n"


def _render_analysis(metrics: list[BenchmarkMetrics]) -> str:
    if len(metrics) < 2:
        return ""

    by_name = {m.run_name: m for m in metrics}
    lines = ["## Analysis", ""]

    quality_ranked = sorted(
        (m for m in metrics if m.quality_score is not None),
        key=lambda m: m.quality_score,  # type: ignore[arg-type,return-value]
        reverse=True,
    )
    if quality_ranked:
        best = quality_ranked[0]
        lines.append(
            f"- Highest quality proxy score: **{best.run_name}** ({best.quality_score:.1f}/10)."
        )

    fastest = min(metrics, key=lambda m: m.latency_seconds)
    lines.append(f"- Fastest: **{fastest.run_name}** ({fastest.latency_seconds:.2f}s).")

    costed = [m for m in metrics if m.estimated_cost_usd is not None]
    if costed:
        cheapest = min(costed, key=lambda m: m.estimated_cost_usd)  # type: ignore[arg-type]
        lines.append(
            f"- Cheapest (measured): **{cheapest.run_name}** (${cheapest.estimated_cost_usd:.4f})."
        )

    cited = [m for m in metrics if m.citation_coverage is not None]
    if cited:
        best_cited = max(cited, key=lambda m: m.citation_coverage)  # type: ignore[arg-type]
        lines.append(
            f"- Best citation coverage: **{best_cited.run_name}** "
            f"({best_cited.citation_coverage:.0%})."
        )

    if "single_agent" in by_name and "multi_agent" in by_name:
        single, multi = by_name["single_agent"], by_name["multi_agent"]
        latency_delta = multi.latency_seconds - single.latency_seconds
        latency_ratio = multi.latency_seconds / max(single.latency_seconds, 1e-9)
        lines.append(
            f"- Multi-agent vs single-agent latency delta: "
            f"{latency_delta:+.2f}s ({latency_ratio:.1f}x)."
        )
        if single.citation_coverage is not None and multi.citation_coverage is not None:
            lines.append(
                f"- Multi-agent vs single-agent citation coverage delta: "
                f"{(multi.citation_coverage - single.citation_coverage):+.0%}."
            )

    return "\n".join(lines)
