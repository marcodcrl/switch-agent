"""Prompt construction and code extraction for the pandas agent.

These cover the failure modes a 1.1B model actually produced on the
benchmark, rather than the happy path: prose instead of code, a fence cut
off by the token limit, and code followed by commentary.
"""
import unittest

import pandas as pd

from agents.pandas_agent import NO_CODE_ERROR, _extract_code, _schema_summary
from agents.prompts import build_pandas_messages


class ExtractCodeTest(unittest.TestCase):
    def test_fenced_block(self):
        raw = 'Sure!\n```python\nresult = len(df)\n```\nHope that helps.'
        self.assertEqual(_extract_code(raw), "result = len(df)")

    def test_unfenced_but_valid_code(self):
        self.assertEqual(_extract_code("result = df['Age'].nunique()"),
                         "result = df['Age'].nunique()")

    def test_prose_returns_empty(self):
        """The whole point: prose must not be passed off as broken code."""
        raw = "The dataset contains 10,000 survey responses (rows)."
        self.assertEqual(_extract_code(raw), "")

    def test_prose_that_looks_like_an_answer_returns_empty(self):
        raw = ("The dataset contains information on the number of respondents "
               "who smoke. The result is 10.")
        self.assertEqual(_extract_code(raw), "")

    def test_unterminated_fence(self):
        """A reply cut off at max_tokens never closes its fence."""
        raw = "```python\nresult = df.shape[0]"
        self.assertEqual(_extract_code(raw), "result = df.shape[0]")

    def test_code_followed_by_commentary(self):
        raw = "```python\nresult = len(df)\nThis gives the number of rows.\n```"
        self.assertEqual(_extract_code(raw), "result = len(df)")

    def test_empty_reply(self):
        self.assertEqual(_extract_code(""), "")
        self.assertEqual(_extract_code("```python\n```"), "")


class SchemaSummaryTest(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            "Age ": ["['25-34']", "['35-44']", "['25-34']"],
            "Score": [1, 2, 3],
            "Long": ["x" * 200, "y" * 200, "z" * 200],
        })

    def test_one_line_per_column_with_quoted_names(self):
        lines = _schema_summary(self.df).splitlines()
        self.assertEqual(len(lines), 3)
        # The trailing space in "Age " must survive and be visible.
        self.assertTrue(lines[0].startswith('- "Age " ('), lines[0])

    def test_long_values_are_truncated(self):
        for line in _schema_summary(self.df).splitlines():
            self.assertLess(len(line), 250, line)

    def test_distinct_values_are_used(self):
        line = _schema_summary(self.df).splitlines()[0]
        self.assertIn("25-34", line)
        self.assertIn("35-44", line)

    def test_shape_is_not_leaked(self):
        """Row/column counts are benchmark answers; they must not be handed
        to the model in the prompt."""
        summary = _schema_summary(self.df)
        self.assertNotIn("3 rows", summary)
        self.assertNotIn("rows", summary.lower())

    def test_no_padding_blowup(self):
        """The old df.head().to_string() form padded to the widest column."""
        wide = pd.DataFrame({f"col_{i}": ["short", "x" * 300] for i in range(20)})
        self.assertLess(len(_schema_summary(wide)), len(wide.head(2).to_string()))


class BuildMessagesTest(unittest.TestCase):
    def test_instruction_is_last(self):
        messages = build_pandas_messages("How many rows?", "- \"Age\" (object)")
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertTrue(messages[1]["content"].rstrip().endswith("assigns to `result`."))

    def test_schema_and_question_are_in_the_user_turn(self):
        """The system turn is fixed few-shot text; the per-dataset schema
        belongs in the user turn, next to the question."""
        messages = build_pandas_messages("How many rows?", "- \"Favourite_Biscuit\" (object)")
        self.assertIn("Favourite_Biscuit", messages[1]["content"])
        self.assertIn("How many rows?", messages[1]["content"])
        self.assertNotIn("Favourite_Biscuit", messages[0]["content"])

    def test_few_shot_examples_do_not_use_real_column_names(self):
        """A worked example using a real column teaches the wrong pattern when
        that column's actual dtype differs -- `Age` here holds stringified
        lists, so an example treating it as a plain string is a trap."""
        system = build_pandas_messages("q", "schema")[0]["content"]
        for column in ("\"Age\"", "\"Gender\""):
            if column in system:
                self.assertIn("ast.literal_eval", system)

    def test_broken_code_is_fed_back(self):
        messages = build_pandas_messages(
            "How many rows?", "schema",
            failed_attempts=[{"code": "result = df.rows", "error": "AttributeError: rows"}])
        body = messages[1]["content"]
        self.assertIn("result = df.rows", body)
        self.assertIn("AttributeError", body)
        self.assertTrue(body.rstrip().endswith("assigns to `result`."))

    def test_prose_reply_gets_a_different_note(self):
        messages = build_pandas_messages(
            "How many rows?", "schema",
            failed_attempts=[{"code": "", "error": NO_CODE_ERROR}])
        self.assertIn("prose, not code", messages[1]["content"])

    def test_long_errors_are_truncated(self):
        messages = build_pandas_messages(
            "How many rows?", "schema",
            failed_attempts=[{"code": "result = 1/0", "error": "E" * 5000}])
        self.assertLess(len(messages[1]["content"]), 1200)
        self.assertIn("[...]", messages[1]["content"])


if __name__ == "__main__":
    unittest.main()
