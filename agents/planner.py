"""PlannerAgent: decides per question whether to use RAG, the pandas agent,
or neither, then tries tools (act -> judge) until one produces a
satisfying answer or the budget (MAX_PLANNER_ITERS) runs out.

RAGTool and PandasTool both expose the same minimal shape (see agents.tool.
Tool) so this file never needs to know either agent's internals -- adding a
third tool later means writing one more wrapper, not touching this loop.
"""
import re
from typing import Any, Dict, List, Optional

from agents.prompts import (
    build_judge_messages,
    build_router_messages,
    parse_judgment,
    parse_route,
)
from core.config import MAX_PLANNER_ITERS

# The router answers in one word, but a model that thinks out loud spends its
# budget on the thought first: "<|thought|>\n<channel|>pandas" is already
# nine tokens. At the old budget of 10 the decision was the last token that
# fit, and a slightly longer thought pushed it out of the reply altogether,
# leaving the route to be guessed from a half-finished sentence.
ROUTER_MAX_TOKENS = 48

# Words that mean "compute something over the respondents". Without one of
# these there is no number to produce, so the pandas agent cannot be right.
QUANTITATIVE_RE = re.compile(
    r"\b(how many|how much|how often do respondents|count|number of|total|sum|"
    r"average|mean|median|percentage|percent|share of|proportion|distribution|"
    r"most common|least common|highest|lowest|correlat\w*|compare\w*|per cent)\b"
)
from rag.prompts import build_messages as build_chat_messages


class RAGTool:
    name = "rag"
    description = "Answers questions from the knowledge base using retrieval-augmented generation."

    def __init__(self, rag_agent):
        self._agent = rag_agent

    def run(self, question, history=None, user_profile=None) -> Dict[str, Any]:
        result = self._agent.answer(question, user_profile=user_profile, history=history, return_sources=True)
        return {
            "answer": result["answer"],
            "success": bool(result["answer"]),
            "sources": result["sources"],
            "prompt": result["prompt"],
            # Carry the group assignment out: /ask reports personalization
            # from this, and the planner rebuilds the result dict, so
            # anything not named here is lost.
            "ml": result.get("ml"),
            # RAG is a single LLM call -- no retries -- so its one "step" is
            # just the exact prompt it sent and the answer it got back.
            "steps": [{
                "attempt": 1,
                "input": {"messages": result["prompt"]},
                "output": {"raw_llm_output": result["answer"], "sources": result["sources"]},
            }],
        }


class PandasTool:
    name = "pandas"
    description = "Answers questions that need a calculation or query over a dataset, by writing and running pandas code."

    def __init__(self, pandas_agent):
        self._agent = pandas_agent

    def run(self, question, history=None, user_profile=None) -> Dict[str, Any]:
        # Pandas questions are single-turn calculations over a fixed
        # dataset -- conversation history / user_profile don't apply here.
        result = self._agent.answer(question)
        return {
            "answer": result["answer"],
            "success": result["success"],
            "code": result.get("code"),
            # Per-retry detail (input messages + raw output + code + exec
            # result for each attempt) -- see PandasAgent.answer().
            "steps": result.get("steps"),
        }


class PlannerAgent:
    """Routes each question to RAG, pandas, or a direct answer, and falls
    through to the other tool if the first choice isn't judged satisfying.
    """

    def __init__(self, llm, rag_agent=None, pandas_agent=None, dataset_summary: str = ""):
        self.llm = llm
        self.dataset_summary = dataset_summary or "(no datasets available)"
        self.tools: Dict[str, Any] = {}
        if rag_agent is not None:
            self.tools["rag"] = RAGTool(rag_agent)
        if pandas_agent is not None:
            self.tools["pandas"] = PandasTool(pandas_agent)
        # Column names across the known datasets, e.g. "diet_type" -- if a
        # question names one of these verbatim, that's a far more reliable
        # routing signal than asking a small model to classify intent, and
        # it's cheaper (no LLM call needed to get there).
        self._pandas_columns = pandas_agent.all_columns() if pandas_agent is not None else []

    @property
    def enricher(self):
        rag_tool = self.tools.get("rag")
        return rag_tool._agent.enricher if rag_tool else None

    def _mentions_dataset_column(self, question: str) -> bool:
        """A column name AND something to compute.

        The name alone is too weak a signal: "Age" and "Gender" are columns,
        so "what is a good age to change your diet?" was being forced to the
        pandas agent, which can only answer with a number. The shortcut now
        fires only when the question also asks for one.
        """
        if "pandas" not in self.tools or not self._pandas_columns:
            return False
        q_lower = question.lower()
        if not any(re.search(rf"\b{re.escape(col)}\b", q_lower) for col in self._pandas_columns):
            return False
        return bool(QUANTITATIVE_RE.search(q_lower))

    def _route(self, question: str) -> Dict[str, Any]:
        """Returns {"route", "input", "output"} -- `input`/`output` are
        exactly what gets recorded as this question's "route" step, so the
        deterministic shortcut and the LLM path both report what actually
        decided the route."""
        if self._mentions_dataset_column(question):
            return {
                "route": "pandas",
                "input": {"question": question, "reason": "checked question against known dataset column names"},
                "output": {"matched_column": True, "chosen_route": "pandas", "note": "deterministic shortcut, no LLM call"},
            }
        messages = build_router_messages(question, self.dataset_summary)
        raw = self.llm.generate(messages=messages, max_new_tokens=ROUTER_MAX_TOKENS)
        route = parse_route(raw)
        return {
            "route": route,
            "input": {"messages": messages},
            "output": {"raw_llm_output": raw, "chosen_route": route},
        }

    def _judge(self, question: str, answer: str) -> Dict[str, Any]:
        """Returns {"satisfied", "input", "output"} for the judge step."""
        if not answer:
            return {
                "satisfied": False,
                "input": {"question": question, "answer": answer},
                "output": {"note": "empty answer, skipped LLM judge", "satisfied": False},
            }
        messages = build_judge_messages(question, answer)
        raw = self.llm.generate(messages=messages, max_new_tokens=10)
        satisfied = parse_judgment(raw)
        return {
            "satisfied": satisfied,
            "input": {"messages": messages},
            "output": {"raw_llm_output": raw, "satisfied": satisfied},
        }

    def _direct_answer(self, question: str, history: Optional[List[Dict[str, str]]]) -> Dict[str, Any]:
        """Returns {"answer", "input", "output"} for the direct-answer step."""
        messages = build_chat_messages(question, history=history)
        answer = self.llm.generate(messages=messages, max_new_tokens=300)
        return {
            "answer": answer,
            "input": {"messages": messages},
            "output": {"raw_llm_output": answer},
        }

    def run(
        self,
        question: str,
        user_profile: Optional[Dict] = None,
        history: Optional[List[Dict[str, str]]] = None,
        return_sources: bool = False,
    ):
        """Alias kept for parity with EnhancedRAGAgent's call interface."""
        return self.answer(question, user_profile=user_profile, history=history, return_sources=return_sources)

    def answer(
        self,
        question: str,
        user_profile: Optional[Dict] = None,
        history: Optional[List[Dict[str, str]]] = None,
        return_sources: bool = False,
    ):
        steps: List[Dict[str, Any]] = []

        route_info = self._route(question)
        route = route_info["route"]
        steps.append({"agent": "planner", "action": "route", "input": route_info["input"], "output": route_info["output"]})

        if route == "none" or route not in self.tools:
            direct = self._direct_answer(question, history)
            steps.append({"agent": "planner", "action": "direct_answer", "input": direct["input"], "output": direct["output"]})
            final = {"answer": direct["answer"], "success": True}
            return self._package(final, "none", steps, return_sources)

        # Try the chosen tool first, then fall back through whatever other
        # tools exist (deterministically -- no point asking the LLM to
        # re-route when we already know what it isn't satisfied with),
        # capped so a misbehaving judge can't loop forever.
        ordered_routes = [route] + [r for r in self.tools if r != route]
        final: Dict[str, Any] = {"answer": "I wasn't able to find an answer.", "success": False}
        final_route = ordered_routes[0]
        best_successful: Optional[Dict[str, Any]] = None
        best_route: Optional[str] = None

        for attempt_route in ordered_routes[:MAX_PLANNER_ITERS]:
            result = self.tools[attempt_route].run(question, history=history, user_profile=user_profile)
            steps.append({"agent": attempt_route, "action": "tool_call", "input": {"question": question}, "output": result})
            final, final_route = result, attempt_route

            if result.get("success"):
                if best_successful is None:
                    best_successful, best_route = result, attempt_route
                judge_info = self._judge(question, result["answer"])
                steps.append({"agent": "planner", "action": "judge", "input": judge_info["input"], "output": judge_info["output"]})
                if judge_info["satisfied"]:
                    break
        else:
            # Exhausted every tool without a judged-satisfying answer. Prefer
            # the best tool call that actually succeeded over whichever tool
            # happened to run last -- a real, computed pandas answer that
            # the judge couldn't confidently bless still beats ending on a
            # "the context doesn't say" non-answer just because RAG ran second.
            if best_successful is not None:
                final, final_route = best_successful, best_route

        return self._package(final, final_route, steps, return_sources)

    @staticmethod
    def _package(final: Dict[str, Any], route: str, steps: List[Dict[str, Any]], return_sources: bool):
        if not return_sources:
            return final["answer"]

        return {
            "answer": final["answer"],
            "sources": final.get("sources", []),
            "prompt": final.get("prompt"),
            "code": final.get("code"),
            "route": route,
            # Only the rag tool personalizes; None on every other route.
            "ml": final.get("ml"),
            # Full step-by-step trace: every "route"/"tool_call"/"judge"/
            # "direct_answer" step the planner took, each with its exact
            # input and output. A "tool_call" step for pandas also carries
            # the pandas agent's own per-retry steps nested in its output.
            "steps": steps,
        }
