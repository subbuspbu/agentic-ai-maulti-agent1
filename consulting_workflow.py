"""LangGraph consulting workflow: Researcher -> Analyst <-> Critic -> Report.

Run:
    python consulting_workflow.py                 # default semiconductor question
    python consulting_workflow.py "Your question" --output report.md
    python consulting_workflow.py --diagram       # print the graph (no API key needed)
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Callable, Literal

from langgraph.graph import END, START, StateGraph
from openai import OpenAIError

from agents import (
    Node,
    WorkflowState,
    make_analyst,
    make_critic,
    make_reporter,
    make_researcher,
)
from llm_client import ChatLLM, llm_from_env

DEFAULT_QUESTION = (
    "We are planning to expand our semiconductor component sourcing. What are the "
    "major supplier risks, and what strategy should we adopt to reduce supply chain "
    "disruptions?"
)
DEFAULT_MAX_REVISIONS = 2
DEFAULT_APPROVAL_THRESHOLD = 8


def build_graph(
    llm: ChatLLM,
    *,
    max_revisions: int = DEFAULT_MAX_REVISIONS,
    approval_threshold: int = DEFAULT_APPROVAL_THRESHOLD,
    on_step_start: Callable[[str], None] | None = None,
):
    """Wire the four agents into a compiled LangGraph.

    The Critic routes back to the Analyst until it approves or the Analyst
    has revised ``max_revisions`` times, so the loop always terminates.
    ``on_step_start(node_name)`` is called just before each agent runs.
    """
    if max_revisions < 0:
        raise ValueError("max_revisions must be 0 or more.")

    def announced(name: str, node: Node) -> Node:
        if on_step_start is None:
            return node

        def wrapper(state: WorkflowState) -> dict:
            on_step_start(name)
            return node(state)

        return wrapper

    def route_after_critic(state: WorkflowState) -> Literal["analyst", "report"]:
        if state.get("approved"):
            return "report"
        if state.get("revision_count", 0) >= max_revisions:
            return "report"
        return "analyst"

    graph = StateGraph(WorkflowState)
    graph.add_node("researcher", announced("researcher", make_researcher(llm)))
    graph.add_node("analyst", announced("analyst", make_analyst(llm)))
    graph.add_node("critic", announced("critic", make_critic(llm, approval_threshold)))
    graph.add_node("report", announced("report", make_reporter(llm)))

    graph.add_edge(START, "researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "critic")
    graph.add_conditional_edges(
        "critic",
        route_after_critic,
        {"analyst": "analyst", "report": "report"},
    )
    graph.add_edge("report", END)
    return graph.compile()


def _run_config(max_revisions: int) -> dict:
    # 4 base steps + 2 per revision loop, with headroom.
    return {"recursion_limit": 10 + 2 * max_revisions}


def run_workflow(
    question: str,
    llm: ChatLLM,
    *,
    max_revisions: int = DEFAULT_MAX_REVISIONS,
    approval_threshold: int = DEFAULT_APPROVAL_THRESHOLD,
) -> WorkflowState:
    app = build_graph(llm, max_revisions=max_revisions, approval_threshold=approval_threshold)
    return app.invoke(
        {"question": question, "revision_count": 0, "trace": []},
        _run_config(max_revisions),
    )


STEP_LABELS = {
    "researcher": "Researcher Agent collected market evidence",
    "analyst": "Analyst Agent drafted the analysis",
    "critic": "Critic Agent reviewed the analysis",
    "report": "Report Agent produced the client report",
}
START_LABELS = {
    "researcher": "Researcher Agent is gathering evidence",
    "analyst": "Analyst Agent is writing the analysis",
    "critic": "Critic Agent is reviewing the analysis",
    "report": "Report Agent is writing the client report",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("question", nargs="?", default=DEFAULT_QUESTION)
    parser.add_argument("--max-revisions", type=int, default=DEFAULT_MAX_REVISIONS)
    parser.add_argument("--threshold", type=int, default=DEFAULT_APPROVAL_THRESHOLD,
                        help="Critic score (0-10) required for approval.")
    parser.add_argument("--output", type=Path, help="Also save the report to this file.")
    parser.add_argument("--diagram", action="store_true",
                        help="Print the graph as Mermaid and exit.")
    args = parser.parse_args()

    if args.diagram:
        app = build_graph(lambda *a, **k: "", max_revisions=args.max_revisions)
        print(app.get_graph().draw_mermaid())
        return 0

    if not 0 <= args.threshold <= 10:
        parser.error("--threshold must be between 0 and 10.")
    if args.max_revisions < 0:
        parser.error("--max-revisions must be 0 or more.")

    step_started = time.monotonic()

    def announce(name: str) -> None:
        nonlocal step_started
        step_started = time.monotonic()
        print(f"... {START_LABELS[name]} (usually 30-90 s)", file=sys.stderr, flush=True)

    try:
        llm = llm_from_env()
        app = build_graph(llm, max_revisions=args.max_revisions,
                          approval_threshold=args.threshold, on_step_start=announce)
        state: WorkflowState = {}
        initial = {"question": args.question, "revision_count": 0, "trace": []}
        for state in app.stream(initial, _run_config(args.max_revisions),
                                stream_mode="values"):
            if not state.get("trace"):
                continue
            step = state["trace"][-1]
            line = f"[{len(state['trace'])}] {STEP_LABELS[step]}"
            if step == "analyst" and state.get("revision_count"):
                line += f" (revision {state['revision_count']})"
            if step == "critic":
                critique = state["critique"]
                if critique["approved"]:
                    verdict = "approved"
                elif state.get("revision_count", 0) >= args.max_revisions:
                    verdict = "not approved, revision limit reached"
                else:
                    verdict = "sent back"
                line += f": score {critique['score']}/10, {verdict}"
            line += f" [{time.monotonic() - step_started:.0f}s]"
            print(line, file=sys.stderr, flush=True)
    except (OpenAIError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not state.get("approved"):
        print("Note: the revision limit was reached before the Critic approved; "
              "unresolved points are listed in the report's limitations.",
              file=sys.stderr)

    report = state["final_report"]
    print("\n" + report)
    if args.output:
        args.output.write_text(report, encoding="utf-8")
        print(f"\nReport saved to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
