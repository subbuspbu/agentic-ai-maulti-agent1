"""The four agents (LangGraph nodes) and the state they share."""

import json
import operator
import re
from typing import Annotated, Any, Callable, TypedDict

from llm_client import ChatLLM


class Critique(TypedDict):
    approved: bool
    score: int
    strengths: list[str]
    gaps: list[str]
    required_changes: list[str]


class WorkflowState(TypedDict, total=False):
    question: str
    research: str
    analysis: str
    critique: Critique
    revision_count: int
    approved: bool
    final_report: str
    # Each node appends its name, so the trace shows the path taken,
    # including every Critic -> Analyst loop.
    trace: Annotated[list[str], operator.add]


Node = Callable[[WorkflowState], dict[str, Any]]


RESEARCHER_SYSTEM = """You are the Researcher Agent at a management consulting firm.
Your job is to gather market intelligence and evidence; you do NOT make recommendations.

For the client question, produce structured research notes in Markdown with these sections:
1. Market context - demand, supply concentration, capacity trends.
2. Supplier landscape - key regions, supplier tiers, concentration by component type.
3. Risk evidence - geopolitical, natural disaster, capacity, single-source, logistics,
   quality, regulatory/export-control and financial-health risks, each with concrete
   examples or past disruption events.
4. Mitigation practices observed in industry - what other companies have done.
5. Data gaps - what should be confirmed with the client or with current sources.

Label each evidence item as [Fact], [Industry estimate] or [Assumption].
You have no live web access: do not invent precise figures, and flag anything
time-sensitive as needing verification."""

ANALYST_SYSTEM = """You are the Analyst Agent at a management consulting firm.
Using ONLY the research notes provided, analyse the problem and develop recommendations.

Produce Markdown with these sections:
1. Key findings - the 4-6 insights that matter most, each tied to evidence.
2. Risk assessment - a table: Risk | Likelihood (H/M/L) | Impact (H/M/L) | Evidence.
3. Recommended strategy - prioritised actions, each with rationale, expected
   benefit, cost or trade-off, and owner function.
4. Implementation roadmap - 0-6 months, 6-18 months, 18+ months.
5. KPIs to monitor supply-chain resilience.
6. Assumptions and open questions.

If reviewer feedback is supplied, address every required change explicitly and
state at the end what you changed."""

CRITIC_SYSTEM = """You are the Critic Agent, a senior partner reviewing an analysis before it
goes to a client. Judge it against the client question and the research notes.

Check: completeness (all major supplier risk types covered), evidence (claims supported
by the research), actionability (specific, prioritised, owned recommendations),
trade-offs (costs and downsides acknowledged), and internal consistency.

Respond with ONLY a JSON object of this shape:
{
  "approved": true or false,
  "score": integer 0-10,
  "strengths": ["..."],
  "gaps": ["..."],
  "required_changes": ["specific instruction the analyst must act on", "..."]
}
Approve only if the analysis is client-ready (score 8 or above). If you do not
approve, required_changes must list concrete, actionable fixes."""

REPORT_SYSTEM = """You are the Report Agent. Turn the approved analysis into a polished,
client-ready consulting report in Markdown:

# Title
## Executive summary (5-7 bullet points a busy executive can act on)
## Situation and context
## Major supplier risks (include the risk table)
## Recommended strategy (prioritised)
## Implementation roadmap
## KPIs and governance
## Assumptions, limitations and next steps

Use a professional, concise tone. Do not add facts that are not in the analysis
or research. Do not mention the internal agents or the review process."""


def _field(label: str, text: str) -> str:
    return f"## {label}\n{text.strip()}\n"


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) or "- (none)"


def parse_critique(raw: str, approval_threshold: int) -> Critique:
    """Turn the critic's JSON into a Critique, tolerating minor format drift."""
    data: Any = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
            except json.JSONDecodeError:
                data = None

    if not isinstance(data, dict):
        return Critique(
            approved=False,
            score=0,
            strengths=[],
            gaps=["The review could not be read."],
            required_changes=[
                "Re-check the analysis for completeness, evidence and actionability."
            ],
        )

    def as_list(value: Any) -> list[str]:
        if isinstance(value, list):
            return [str(item) for item in value if str(item).strip()]
        if isinstance(value, str) and value.strip():
            return [value]
        return []

    try:
        score = int(data.get("score", 0))
    except (TypeError, ValueError):
        score = 0
    score = max(0, min(10, score))

    return Critique(
        # Both the critic's verdict and the numeric bar must pass.
        approved=bool(data.get("approved")) and score >= approval_threshold,
        score=score,
        strengths=as_list(data.get("strengths")),
        gaps=as_list(data.get("gaps")),
        required_changes=as_list(data.get("required_changes")),
    )


def make_researcher(llm: ChatLLM) -> Node:
    def researcher(state: WorkflowState) -> dict[str, Any]:
        research = llm(RESEARCHER_SYSTEM, _field("Client question", state["question"]))
        return {"research": research, "trace": ["researcher"]}

    return researcher


def make_analyst(llm: ChatLLM) -> Node:
    def analyst(state: WorkflowState) -> dict[str, Any]:
        prompt = _field("Client question", state["question"]) + _field(
            "Research notes", state["research"]
        )
        critique = state.get("critique")
        revision_count = state.get("revision_count", 0)

        # A critique already in state means the critic sent this work back.
        if critique and not critique["approved"]:
            revision_count += 1
            prompt += _field("Your previous analysis", state["analysis"])
            prompt += _field(
                f"Reviewer feedback (score {critique['score']}/10) - required changes",
                _bullets(critique["required_changes"]),
            )
            prompt += _field("Reviewer-identified gaps", _bullets(critique["gaps"]))
            prompt += "\nRevise the analysis to resolve every required change."

        analysis = llm(ANALYST_SYSTEM, prompt)
        return {
            "analysis": analysis,
            "revision_count": revision_count,
            "trace": ["analyst"],
        }

    return analyst


def make_critic(llm: ChatLLM, approval_threshold: int) -> Node:
    def critic(state: WorkflowState) -> dict[str, Any]:
        prompt = (
            _field("Client question", state["question"])
            + _field("Research notes", state["research"])
            + _field("Analysis to review", state["analysis"])
        )
        critique = parse_critique(llm(CRITIC_SYSTEM, prompt, json_output=True), approval_threshold)
        return {"critique": critique, "approved": critique["approved"], "trace": ["critic"]}

    return critic


def make_reporter(llm: ChatLLM) -> Node:
    def reporter(state: WorkflowState) -> dict[str, Any]:
        prompt = (
            _field("Client question", state["question"])
            + _field("Research notes", state["research"])
            + _field("Final analysis", state["analysis"])
        )
        critique = state.get("critique")
        if critique and not critique["approved"]:
            # The revision budget ran out before the critic approved.
            prompt += _field(
                "Unresolved review points",
                _bullets(critique["required_changes"] + critique["gaps"]),
            )
            prompt += (
                "\nThe analysis did not fully pass quality review. In the "
                "'Assumptions, limitations and next steps' section, state these "
                "unresolved points plainly as items requiring further work."
            )
        report = llm(REPORT_SYSTEM, prompt)
        return {"final_report": report, "trace": ["report"]}

    return reporter
