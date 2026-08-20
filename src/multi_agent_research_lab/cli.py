"""Command-line entrypoint for the lab starter."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer
import yaml
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import StudentTodoError
from multi_agent_research_lab.core.schemas import BenchmarkMetrics, ResearchQuery
from multi_agent_research_lab.core.state import ResearchState
from multi_agent_research_lab.evaluation.benchmark import run_benchmark, summarize_runs
from multi_agent_research_lab.evaluation.report import render_markdown_report
from multi_agent_research_lab.graph.baseline import run_single_agent
from multi_agent_research_lab.graph.workflow import MultiAgentWorkflow
from multi_agent_research_lab.observability.logging import configure_logging
from multi_agent_research_lab.services.storage import LocalArtifactStore

app = typer.Typer(help="Multi-Agent Research Lab starter CLI")
console = Console()


def _init() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)


def _parse_query(query: str) -> ResearchQuery:
    try:
        return ResearchQuery(query=query)
    except ValidationError as exc:
        console.print(
            Panel.fit(
                f"Invalid query: {exc.errors()[0]['msg']}",
                title="Input Error",
                style="red",
            )
        )
        raise typer.Exit(code=1) from exc


def _run_multi_agent(query_text: str) -> ResearchState:
    state = ResearchState(request=ResearchQuery(query=query_text))
    return MultiAgentWorkflow().run(state)


@app.command()
def baseline(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the single-agent baseline: one LLM call, no search, no analysis."""

    _init()
    _parse_query(query)
    state = run_single_agent(query)
    console.print(Panel.fit(state.final_answer or "(no answer)", title="Single-Agent Baseline"))


@app.command("multi-agent")
def multi_agent(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the multi-agent workflow: Supervisor + Researcher + Analyst + Writer (+ Critic)."""

    _init()
    _parse_query(query)
    try:
        result = _run_multi_agent(query)
    except StudentTodoError as exc:
        console.print(Panel.fit(str(exc), title="Expected TODO", style="yellow"))
        raise typer.Exit(code=2) from exc

    console.print(Panel.fit(result.final_answer or "(no answer)", title="Multi-Agent Answer"))
    console.print(f"[dim]Route history: {' -> '.join(result.route_history)}[/dim]")
    if result.errors:
        console.print(
            Panel.fit("\n".join(result.errors), title="Errors / guardrail events", style="yellow")
        )


@app.command()
def trace(
    query: Annotated[str, typer.Option("--query", "-q", help="Research query")],
) -> None:
    """Run the multi-agent workflow and print/export its full execution trace."""

    _init()
    _parse_query(query)
    result = _run_multi_agent(query)

    table = Table(title="Execution trace")
    table.add_column("#", justify="right")
    table.add_column("Event")
    table.add_column("Payload")
    for idx, event in enumerate(result.trace, start=1):
        table.add_row(str(idx), event["name"], str(event["payload"]))
    console.print(table)

    store = LocalArtifactStore()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = store.write_text(f"trace_{timestamp}.json", result.model_dump_json(indent=2))
    console.print(f"[dim]Full state + trace exported to {path}[/dim]")


@app.command()
def benchmark(
    config_path: Annotated[
        str, typer.Option("--config", "-c", help="YAML config with benchmark.queries")
    ] = "configs/lab_default.yaml",
    output: Annotated[
        str, typer.Option("--output", "-o", help="Markdown report output path")
    ] = "reports/benchmark_report.md",
) -> None:
    """Run every configured query through both baseline and multi-agent, then report."""

    _init()
    config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    queries: list[str] = config["benchmark"]["queries"]

    store = LocalArtifactStore()
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    trace_links: dict[str, str] = {}
    aggregated: list[BenchmarkMetrics] = []

    for run_name, runner in (("single_agent", run_single_agent), ("multi_agent", _run_multi_agent)):
        per_query_metrics: list[BenchmarkMetrics] = []
        per_query_states: list[ResearchState] = []
        for query_text in queries:
            console.print(f"[dim]Running {run_name} on: {query_text!r}[/dim]")
            state, metrics = run_benchmark(run_name, query_text, runner)
            per_query_metrics.append(metrics)
            per_query_states.append(state)

        trace_path = store.write_text(
            f"trace_{run_name}_{timestamp}.json",
            "[\n" + ",\n".join(s.model_dump_json(indent=2) for s in per_query_states) + "\n]\n",
        )
        trace_links[run_name] = str(trace_path).replace("\\", "/")
        aggregated.append(summarize_runs(run_name, per_query_metrics))

    report_md = render_markdown_report(aggregated, trace_links=trace_links)
    report_path = Path(output)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8")

    console.print(report_md)
    console.print(f"[bold green]Report written to {report_path}[/bold green]")


if __name__ == "__main__":
    app()
