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

    def test_a_decision_on_its_own_line_is_taken(self):
        self.assertEqual(self.parse("Let me think about this.\npandas"), "pandas")
        self.assertEqual(self.parse("Reasoning here\nAnswer: none"), "none")

    def test_an_echo_of_the_prompt_decides_nothing(self):
        """"Answer with exactly one of: pandas, rag, none" echoed back names
        all three. Guessing from it is worse than the safe default."""
        self.assertEqual(self.parse("pandas, rag, none"), "rag")
        self.assertEqual(self.parse("Answer with exactly one of: pandas, rag, none"), "rag")

    def test_an_ambiguous_line_falls_through_to_a_clear_one(self):
        self.assertEqual(self.parse("either pandas or rag\npandas"), "pandas")

    def test_unrecognisable_output_falls_back_to_rag(self):
        self.assertEqual(self.parse("I am not sure what to do"), "rag")
        self.assertEqual(self.parse(""), "rag")

    def test_case_and_punctuation(self):
        self.assertEqual(self.parse("  PANDAS.  "), "pandas")
        self.assertEqual(self.parse("Answer: RAG"), "rag")


if __name__ == "__main__":
    unittest.main()


class ShortcutTest(unittest.TestCase):
    """The deterministic pandas shortcut: a column name AND a number to compute."""

    def planner(self, columns=("age", "gender", "how often do you eat legumes?")):
        from agents.planner import PlannerAgent
        p = PlannerAgent.__new__(PlannerAgent)
        p.tools = {"pandas": object(), "rag": object()}
        p._pandas_columns = list(columns)
        return p

    # The question that was misrouted on the server.
    SFSC = ("How do short food supply chains (SFSCs) contribute to the development of "
            "sustainable food systems through alternative economic rules and social "
            "relationships, and what role do embeddedness, economic practices, and scaling "
            "up play in promoting sustainability and local development?")

    def test_the_conceptual_question_does_not_trigger_the_shortcut(self):
        self.assertFalse(self.planner()._mentions_dataset_column(self.SFSC))

    def test_a_column_name_alone_is_not_enough(self):
        """'Age' is a column, but this wants an explanation, not a number."""
        self.assertFalse(self.planner()._mentions_dataset_column(
            "What is a good age to start eating more sustainably?"))

    def test_a_column_plus_a_calculation_fires(self):
        for q in ("What is the average age of respondents?",
                  "How many respondents selected Other for gender?",
                  "What is the distribution of age in the survey?"):
            self.assertTrue(self.planner()._mentions_dataset_column(q), q)

    def test_a_calculation_without_a_column_does_not_fire(self):
        """Left to the router, which may still pick pandas -- the shortcut
        only claims the cases it is certain about."""
        self.assertFalse(self.planner()._mentions_dataset_column(
            "How many people in the world are vegetarian?"))

    def test_no_pandas_tool_means_no_shortcut(self):
        p = self.planner()
        p.tools = {"rag": object()}
        self.assertFalse(p._mentions_dataset_column("What is the average age of respondents?"))


class RouterPromptTest(unittest.TestCase):
    def test_rag_is_offered_first_and_described_as_the_usual_answer(self):
        from agents.prompts import ROUTER_PROMPT
        self.assertLess(ROUTER_PROMPT.index("- rag:"), ROUTER_PROMPT.index("- pandas:"))
        self.assertIn("usual answer", ROUTER_PROMPT)

    def test_pandas_is_defined_narrowly(self):
        from agents.prompts import ROUTER_PROMPT
        self.assertIn("ONLY when", ROUTER_PROMPT)
        self.assertIn("If no number has to be calculated", ROUTER_PROMPT)

    def test_worked_examples_cover_all_three_routes(self):
        from agents.prompts import ROUTER_PROMPT
        for route in ("Answer: pandas", "Answer: rag", "Answer: none"):
            self.assertIn(route, ROUTER_PROMPT)

    def test_the_budget_allows_for_a_thinking_preamble(self):
        """'<|thought|>\\n<channel|>pandas' is nine tokens on its own."""
        from agents.planner import ROUTER_MAX_TOKENS
        self.assertGreaterEqual(ROUTER_MAX_TOKENS, 32)
