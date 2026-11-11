"""Reasoning-channel stripping and route parsing.

Both were written against output from a model that thinks out loud, which
reached production as control tokens in user-visible answers and as routes
chosen by the model's own explanation rather than its decision.
"""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.text import strip_reasoning  # noqa: E402

# Verbatim from the Gemma run (results_profile.json).
REAL = "<|channel>thought\n<channel|>Based on the passages, eat more vegetables."
REAL_ROUTER = "<|thought|>\n<channel|>rag"


class StripReasoningTest(unittest.TestCase):
    def test_the_shape_that_reached_production(self):
        self.assertEqual(strip_reasoning(REAL), "Based on the passages, eat more vegetables.")

    def test_router_output(self):
        self.assertEqual(strip_reasoning(REAL_ROUTER), "rag")

    def test_answer_after_the_last_marker_wins(self):
        self.assertEqual(
            strip_reasoning("<|channel|>analysis thinking... <|channel|>final<|message|>The answer."),
            "The answer.")

    def test_a_lone_opening_marker_keeps_the_text_after_it(self):
        """Only one marker: everything after it is kept, channel name and all.
        No reply in the run had this shape, and guessing which leading word is
        a channel name risks clipping an answer that starts with "Final"."""
        self.assertEqual(strip_reasoning("<|channel>thought\nthe answer"), "thought\nthe answer")

    def test_a_clipped_opening_marker_still_works(self):
        self.assertEqual(strip_reasoning("thought\n<channel|>Since the context says X."),
                         "Since the context says X.")

    def test_plain_output_is_untouched(self):
        self.assertEqual(strip_reasoning("Just an ordinary answer."), "Just an ordinary answer.")

    def test_reasoning_only_output_is_not_emptied(self):
        """Better to hand back the thinking than nothing at all."""
        out = strip_reasoning("<|channel|>thought I am not sure")
        self.assertTrue(out)
        self.assertNotIn("<|", out)

    def test_empty_and_none(self):
        self.assertEqual(strip_reasoning(""), "")
        self.assertEqual(strip_reasoning(None), "")

    def test_markers_inside_the_answer_are_removed(self):
        self.assertNotIn("channel", strip_reasoning("<|channel|>x<|channel|>a b").lower())


class ParseRouteTest(unittest.TestCase):
    def setUp(self):
        from agents.prompts import parse_route
        self.parse = parse_route

    def test_a_bare_label(self):
        for label in ("pandas", "rag", "none"):
            self.assertEqual(self.parse(label), label)

    def test_the_router_output_from_the_run(self):
        self.assertEqual(self.parse(REAL_ROUTER), "rag")
        self.assertEqual(self.parse("<|thought|>\n<channel|>pandas"), "pandas")

    def test_reasoning_that_names_the_other_tool_does_not_win(self):
        """The regression: scanning labels in a fixed order sent anything
        mentioning 'pandas' to pandas, including a reply ruling it out."""
        self.assertEqual(self.parse("This is not a pandas question, so: rag"), "rag")
        self.assertEqual(self.parse("<|thought|>not rag, needs a calculation<channel|>pandas"), "pandas")

    def test_the_last_decision_wins(self):
        self.assertEqual(self.parse("rag ... actually pandas"), "pandas")
        self.assertEqual(self.parse("pandas ... actually none"), "none")

    def test_unrecognisable_output_falls_back_to_rag(self):
        self.assertEqual(self.parse("I am not sure what to do"), "rag")
        self.assertEqual(self.parse(""), "rag")

    def test_case_and_punctuation(self):
        self.assertEqual(self.parse("  PANDAS.  "), "pandas")
        self.assertEqual(self.parse("Answer: RAG"), "rag")


if __name__ == "__main__":
    unittest.main()
