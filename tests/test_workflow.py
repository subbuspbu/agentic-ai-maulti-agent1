import json
import os
import unittest
from unittest.mock import patch

from agents import (
    ANALYST_SYSTEM,
    CRITIC_SYSTEM,
    REPORT_SYSTEM,
    RESEARCHER_SYSTEM,
    parse_critique,
)
from consulting_workflow import run_workflow
from llm_client import llm_from_env


class ScriptedLLM:
    """Fake model: answers by agent role and records every prompt it gets."""

    def __init__(self, critic_replies: list[dict]) -> None:
        self.critic_replies = list(critic_replies)
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str, *, json_output: bool = False) -> str:
        role = {
            RESEARCHER_SYSTEM: "researcher",
            ANALYST_SYSTEM: "analyst",
            CRITIC_SYSTEM: "critic",
            REPORT_SYSTEM: "report",
        }[system]
        self.calls.append((role, user))
        if role == "critic":
            assert json_output
            return json.dumps(self.critic_replies.pop(0))
        if role == "analyst":
            drafts = sum(1 for r, _ in self.calls if r == "analyst")
            return f"analysis draft {drafts}"
        return f"{role} output"

    def prompts_for(self, role: str) -> list[str]:
        return [user for r, user in self.calls if r == role]


APPROVE = {"approved": True, "score": 9, "strengths": ["clear"], "gaps": [],
           "required_changes": []}
REJECT = {"approved": False, "score": 5, "strengths": [],
          "gaps": ["no geopolitical risk"], "required_changes": ["Add export-control risk"]}


class WorkflowTests(unittest.TestCase):
    def test_approved_first_time_runs_each_agent_once(self) -> None:
        llm = ScriptedLLM([APPROVE])
        state = run_workflow("Q?", llm)

        self.assertEqual(state["trace"], ["researcher", "analyst", "critic", "report"])
        self.assertTrue(state["approved"])
        self.assertEqual(state["revision_count"], 0)
        self.assertEqual(state["final_report"], "report output")

    def test_critic_sends_work_back_with_feedback(self) -> None:
        llm = ScriptedLLM([REJECT, APPROVE])
        state = run_workflow("Q?", llm)

        self.assertEqual(
            state["trace"],
            ["researcher", "analyst", "critic", "analyst", "critic", "report"],
        )
        self.assertEqual(state["revision_count"], 1)
        self.assertEqual(state["analysis"], "analysis draft 2")
        revision_prompt = llm.prompts_for("analyst")[1]
        self.assertIn("Add export-control risk", revision_prompt)
        self.assertIn("analysis draft 1", revision_prompt)
        self.assertNotIn("Reviewer feedback", llm.prompts_for("analyst")[0])
        self.assertNotIn("Unresolved review points", llm.prompts_for("report")[0])

    def test_loop_stops_at_revision_limit_and_flags_report(self) -> None:
        llm = ScriptedLLM([REJECT, REJECT, REJECT])
        state = run_workflow("Q?", llm, max_revisions=2)

        self.assertEqual(state["trace"].count("analyst"), 3)
        self.assertEqual(state["trace"][-1], "report")
        self.assertFalse(state["approved"])
        self.assertIn("Unresolved review points", llm.prompts_for("report")[0])
        self.assertIn("Add export-control risk", llm.prompts_for("report")[0])

    def test_score_below_threshold_is_not_approved(self) -> None:
        llm = ScriptedLLM([{**APPROVE, "score": 7}, APPROVE])
        state = run_workflow("Q?", llm, approval_threshold=8)
        self.assertEqual(state["revision_count"], 1)


class ParseCritiqueTests(unittest.TestCase):
    def test_extracts_json_wrapped_in_text(self) -> None:
        raw = 'Here you go:\n```json\n{"approved": true, "score": "9"}\n```'
        critique = parse_critique(raw, 8)
        self.assertTrue(critique["approved"])
        self.assertEqual(critique["score"], 9)

    def test_unreadable_output_is_a_rejection_with_feedback(self) -> None:
        critique = parse_critique("not json at all", 8)
        self.assertFalse(critique["approved"])
        self.assertTrue(critique["required_changes"])

    def test_score_is_clamped(self) -> None:
        self.assertEqual(parse_critique('{"approved": true, "score": 42}', 8)["score"], 10)


class ProviderConfigTests(unittest.TestCase):
    def test_missing_key_raises_clear_error(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "groq"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "GROQ_API_KEY"):
                llm_from_env()

    def test_unknown_provider_rejected(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "other"}, clear=True):
            with self.assertRaises(ValueError):
                llm_from_env()


if __name__ == "__main__":
    unittest.main()
