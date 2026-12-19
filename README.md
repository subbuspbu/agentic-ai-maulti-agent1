# Multi-Agent Consulting Workflow (LangGraph)

A LangGraph workflow in which four agents answer a client question together:

> We are planning to expand our semiconductor component sourcing. What are the
> major supplier risks, and what strategy should we adopt to reduce supply chain
> disruptions?

One LLM call gives you one unchecked answer. This workflow splits the work
into research, analysis, review and reporting. A review step can also send the
analysis back for another draft.

## Agents

| Agent | Responsibility | Output in state |
|---|---|---|
| **Researcher** | Collects market intelligence and evidence, labelled `[Fact]` / `[Industry estimate]` / `[Assumption]`. Makes no recommendations. | `research` |
| **Analyst** | Analyses the evidence: key findings, a risk table (likelihood × impact), a prioritised strategy, a roadmap, KPIs. On a revision it receives the critic's required changes. | `analysis`, `revision_count` |
| **Critic** | Scores the analysis 0–10 for completeness, evidence, actionability, trade-offs and consistency. Returns JSON with `approved`, `score`, `gaps` and `required_changes`. | `critique`, `approved` |
| **Report** | Turns the approved analysis into a client-ready report with an executive summary, risks, strategy, roadmap, KPIs and limitations. | `final_report` |

## Workflow

```mermaid
graph TD
    START([start]) --> researcher[Researcher Agent]
    researcher --> analyst[Analyst Agent]
    analyst --> critic{Critic Agent}
    critic -- "not approved and<br/>revisions left" --> analyst
    critic -- "approved, or<br/>revision limit reached" --> report[Report Agent]
    report --> END([end])
```

Run `python consulting_workflow.py --diagram` to print the Mermaid diagram that
LangGraph generates from the compiled graph.

### Routing rule (Critic → Analyst loop)

After every review, `route_after_critic` in
[consulting_workflow.py](consulting_workflow.py) decides where to go next:

1. The analysis is **approved** when the critic sets `approved: true` **and** its
   score reaches the threshold (default **8/10**). It then goes to the Report Agent.
2. Otherwise, if the Analyst has revised fewer than `max_revisions` times
   (default **2**), the work goes **back to the Analyst** with the critic's
   required changes and gaps.
3. Once the revision limit is reached, the work goes to the Report Agent anyway.
   The reporter receives the unresolved review points and must list them under
   *Assumptions, limitations and next steps*, so the client report does not
   hide a failed review.

The revision limit guarantees the loop terminates. LangGraph's `recursion_limit`
is set from it as an extra safeguard.

### Shared state

```python
class WorkflowState(TypedDict, total=False):
    question: str
    research: str
    analysis: str            # latest draft; overwritten on each revision
    critique: Critique       # approved, score, strengths, gaps, required_changes
    revision_count: int      # times the critic sent the work back
    approved: bool
    final_report: str
    trace: Annotated[list[str], operator.add]   # path taken, e.g. analyst → critic → analyst
```

## Files

| File | Purpose |
|---|---|
| [consulting_workflow.py](consulting_workflow.py) | Builds the graph (nodes, edges, conditional routing) and the CLI |
| [agents.py](agents.py) | State schema, agent prompts, node functions, critic JSON parsing |
| [llm_client.py](llm_client.py) | OpenAI-compatible client for Groq or xAI, configured from `.env` |
| [tests/test_workflow.py](tests/test_workflow.py) | Offline tests with a scripted fake model; no API key needed |
| [multi_agent_consulting_workflow.ipynb](multi_agent_consulting_workflow.ipynb) | Step-by-step Google Colab version of the whole workflow, with a free fake-model practice run |

## Google Colab notebook

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/subbuspbu/agentic-ai-maulti-agent1/blob/main/multi_agent_consulting_workflow.ipynb)

The notebook builds the same workflow one concept at a time: state, each agent, the routing rule, then the graph. Steps 1–11 run without an API key, using a fake model to show the Critic → Analyst loop. In Colab, store your key under **Secrets** (the key icon in the left sidebar) as `XAI_API_KEY` or `GROQ_API_KEY`.

## Setup

Requires Python 3.10 or newer.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Set one LLM provider in `.env`:

- **Groq (default):** set `GROQ_API_KEY` and keep `LLM_PROVIDER=groq`.
- **xAI:** set `XAI_API_KEY` and change `LLM_PROVIDER=xai`.

## Run

```powershell
# Default semiconductor question; progress goes to stderr, the report to stdout
python consulting_workflow.py --output report.md

# Your own question, a stricter critic and more revision rounds
python consulting_workflow.py "How should we de-risk our battery cell suppliers?" --threshold 9 --max-revisions 3
```

Example progress output:

```text
... Researcher Agent is gathering evidence (usually 30-90 s)
[1] Researcher Agent collected market evidence [72s]
... Analyst Agent is writing the analysis (usually 30-90 s)
[2] Analyst Agent drafted the analysis [65s]
... Critic Agent is reviewing the analysis (usually 30-90 s)
[3] Critic Agent reviewed the analysis: score 6/10, sent back [40s]
...
[6] Report Agent produced the client report [80s]
```

A full run takes about 5–10 minutes: each step is one LLM call, and there are 4 to 8 of them. Each request times out after 3 minutes, so a stuck call fails instead of hanging.

## Test

```powershell
python -m unittest discover -s tests -v
```

The tests cover: first-pass approval, a send-back that carries feedback into the
next draft, the revision limit and its flagged report, and the score threshold.
They also cover critic-output parsing and provider configuration.

## Limitations

- The Researcher has **no live web access**. Its evidence comes from the
  model's training data and may be out of date. The prompt tells it to flag
  time-sensitive items rather than invent figures. Verify those items before
  you give the report to a client. To use live sources, give the Researcher a
  search tool or a document retriever.
- The Critic is an LLM reviewing another LLM's output. It improves structure
  and completeness but does not check facts.
