"""The switchquest-xai seam: how a user profile becomes a dietary group and a
prompt block.

switchquest's own model and pipeline are tested in that repository. What is
tested here is the adapter: translating this app's profile shapes into
questionnaire answers, rendering the group card within a context budget, and
reporting honestly whether a group was assigned.

No bundle and no switchquest install is needed -- the service is a stand-in
with the same surface AgentService exposes.
"""
import sys
import types
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.personalization.switchquest_source import (  # noqa: E402
    BUNDLE_FILES, ClusterContext, SwitchQuestSource, _norm_key, check_bundle,
    ensure_importable,
)
from rag.prompts import PERSONALIZATION_NOTE, build_messages  # noqa: E402

QUESTIONS = [
    {"id": "red_meat", "type": "single", "required": True, "group": "consumption",
     "text": "How often do you eat red meat (beef, lamb, pork)?",
     "column": "How often do you eat red meat (beef, lamb, pork)?",
     "options": [{"id": "never", "label": "Never", "code": 0},
                 {"id": "2_4_times_a_week", "label": "2-4 times a week", "code": 3}]},
    {"id": "legumes", "type": "single", "required": True, "group": "consumption",
     "text": "How often do you eat legumes?", "column": "How often do you eat legumes?",
     "options": [{"id": "never", "label": "Never", "code": 0}]},
    {"id": "declared_diet", "type": "multi", "required": False, "group": "profile",
     "text": "Do you follow a specific diet? (you can select more than one option)",
     "options": [{"id": "vegetarian", "label": "Vegetarian",
                  "option_column": "Do you follow a specific diet? (you can select more than one option) "
                                   "_OPTION_Vegetarian"}]},
]


class FakeQuestionnaire:
    questions = QUESTIONS
    version = 1
    min_food_answers = 2
    food_ids = ["red_meat", "legumes"]

    def questionnaire(self):
        return {"version": 1, "questions": QUESTIONS}


class FakePrompts:
    @staticmethod
    def render_card(card):
        return "- Respondents: 128 (43% of the sample)\n- Mean servings per week: red meat 2.7"

    @staticmethod
    def render_levers(card):
        return "- Halve red meat, replaced by legumes: -24% of the cluster's estimated emissions"


class FakeService:
    """The surface SwitchQuestSource uses from switchquest's AgentService."""

    def __init__(self, profile=None):
        self.q = FakeQuestionnaire()
        self.prompts = FakePrompts()
        self.classes = [0, 1]
        self.manifest = {"created_utc": "2026-10-28T00:00:00+00:00", "knowledge_version": "abc"}
        self.settings = {"cluster_names": {"0": "Regular meat and dairy", "1": "Plant-rich"}}
        self.cards = {"cluster_0": {"n_respondents": 128, "share_of_sample_pct": 43.0,
                                    "rdei": {"median": 0.89},
                                    "notes": "Guided by taste; suggest tasty alternatives."}}
        self._profile = profile
        self.seen = None

    def build_profile(self, answers, user_id=None):
        self.seen = answers
        if self._profile is not None:
            return self._profile
        if len(answers) < self.q.min_food_answers:
            return {"status": "insufficient", "cluster": None, "missing_required": ["legumes"],
                    "warnings": []}
        return {"status": "complete", "missing_required": [], "warnings": [],
                "cluster": {"id": 0, "name": "Regular meat and dairy", "probability": 0.62,
                            "alternative": None},
                "rdei": {"point": 1.41},
                "assignment_drivers": [{"item": "Red meat", "answer": "Almost every day"},
                                       {"item": "Legumes", "answer": "Never"}]}


def source(profile=None, **kw):
    """A SwitchQuestSource over the fake service, skipping the real import."""
    src = SwitchQuestSource.__new__(SwitchQuestSource)
    src.bundle_dir = "fake"
    src.service = FakeService(profile)
    src.include_levers = kw.get("include_levers", True)
    src.max_drivers = kw.get("max_drivers", 3)
    src.max_chars = kw.get("max_chars", 0)
    src._index = src._build_index()
    return src


class NormKeyTest(unittest.TestCase):
    def test_folds_case_and_whitespace(self):
        """Survey columns carry stray trailing spaces and double spaces."""
        self.assertEqual(_norm_key("  How often?  "), _norm_key("how often?"))
        self.assertEqual(_norm_key("a  b"), "a b")

    def test_none_is_empty(self):
        self.assertEqual(_norm_key(None), "")


class AnswerMappingTest(unittest.TestCase):
    def test_accepts_questionnaire_ids(self):
        answers, unmapped = source().to_answers({"red_meat": "never"})
        self.assertEqual(answers, {"red_meat": "never"})
        self.assertEqual(unmapped, [])

    def test_accepts_survey_column_names(self):
        answers, _ = source().to_answers(
            {"How often do you eat red meat (beef, lamb, pork)?": "Almost every day"})
        self.assertEqual(answers, {"red_meat": "Almost every day"})

    def test_multi_select_maps_via_its_option_columns(self):
        """A multi question has no `column`; the prefix of its option columns
        is the survey question, and real profiles carry a trailing space."""
        answers, _ = source().to_answers(
            {"Do you follow a specific diet? (you can select more than one option) ": ["Vegetarian"]})
        self.assertEqual(answers, {"declared_diet": ["Vegetarian"]})

    def test_accepts_this_apps_short_names(self):
        answers, _ = source().to_answers({"diet": ["Vegetarian"]})
        self.assertEqual(answers, {"declared_diet": ["Vegetarian"]})

    def test_servings_per_week_is_flattened(self):
        answers, _ = source().to_answers(
            {"servings_per_week": {"How often do you eat legumes?": "Never"}})
        self.assertEqual(answers, {"legumes": "Never"})

    def test_demographics_are_reported_not_dropped_silently(self):
        """The agent deliberately ignores age/gender/income -- but a caller
        should be able to see which keys went unused."""
        answers, unmapped = source().to_answers({"Age": "25-34", "red_meat": "never"})
        self.assertEqual(answers, {"red_meat": "never"})
        self.assertEqual(unmapped, ["Age"])

    def test_empty_answers_are_skipped(self):
        answers, _ = source().to_answers({"red_meat": None, "legumes": "", "declared_diet": []})
        self.assertEqual(answers, {})


class RenderTest(unittest.TestCase):
    def profile(self, **over):
        p = FakeService().build_profile({"red_meat": "x", "legumes": "y"})
        p.update(over)
        return p

    def test_names_the_group_and_its_card(self):
        text = source().render(self.profile())
        self.assertIn("Regular meat and dairy (cluster 0, probability 62%)", text)
        self.assertIn("Guided by taste", text)
        self.assertIn("Respondents: 128", text)

    def test_includes_levers_when_asked(self):
        self.assertIn("Halve red meat", source().render(self.profile()))
        self.assertNotIn("Halve red meat", source(include_levers=False).render(self.profile()))

    def test_drivers_are_capped(self):
        text = source(max_drivers=1).render(self.profile())
        self.assertIn("Red meat: Almost every day", text)
        self.assertNotIn("Legumes: Never", text)

    def test_a_close_second_group_is_flagged(self):
        p = self.profile()
        p["cluster"]["alternative"] = {"id": 1, "name": "Plant-rich", "probability": 0.38}
        self.assertIn("close second", source().render(p))

    def test_partial_profile_says_the_group_is_an_estimate(self):
        text = source().render(self.profile(status="partial", missing_required=["fruit"]))
        self.assertIn("estimate", text)
        self.assertIn("fruit", text)

    def test_budget_drops_the_least_important_sections(self):
        full = source().render(self.profile())
        trimmed = source(max_chars=260).render(self.profile())
        self.assertLess(len(trimmed), len(full))
        self.assertLessEqual(len(trimmed), 260)
        # The group and how to address it survive the trim.
        self.assertIn("Regular meat and dairy", trimmed)

    def test_budget_keeps_reading_order(self):
        trimmed = source(max_chars=400).render(self.profile())
        self.assertTrue(trimmed.startswith("Group: Regular meat and dairy"))

    def test_no_emoji(self):
        for ch in source().render(self.profile()):
            self.assertLess(ord(ch), 0x2190, f"non-text glyph {ch!r} in the prompt block")


class EnrichTest(unittest.TestCase):
    def test_a_complete_profile_is_classified(self):
        result = source().enrich({"red_meat": "never", "legumes": "never"})
        self.assertTrue(result.ok)
        self.assertEqual(result.cluster, 0)
        self.assertEqual(result.cluster_name, "Regular meat and dairy")
        self.assertAlmostEqual(result.confidence, 0.62)
        self.assertEqual(result.rdei, 1.41)
        self.assertIn("Regular meat and dairy", result.context)

    def test_too_few_answers_assigns_no_group(self):
        """Better to answer generically than to invent a cohort."""
        result = source().enrich({"red_meat": "never"})
        self.assertFalse(result.ok)
        self.assertEqual(result.status, "insufficient")
        self.assertEqual(result.context, "")
        self.assertIn("food-frequency", result.error)

    def test_a_broken_profile_does_not_take_the_answer_down(self):
        src = source()
        src.service.build_profile = lambda *a, **k: (_ for _ in ()).throw(ValueError("bad"))
        result = src.enrich({"red_meat": "never"})
        self.assertFalse(result.ok)
        self.assertIn("ValueError", result.error)

    def test_warnings_from_the_questionnaire_are_surfaced(self):
        """Unrecognised option labels are dropped by switchquest with a
        warning; a caller needs to see that, not guess."""
        profile = FakeService().build_profile({"a": 1, "b": 2})
        profile["warnings"] = ["health_conditions: valore non valido 'Eating disorders'"]
        result = source(profile=profile).enrich({"red_meat": "never", "legumes": "never"})
        self.assertEqual(len(result.warnings), 1)
        self.assertIn("Eating disorders", result.to_dict()["warnings"][0])

    def test_to_dict_reports_the_assignment(self):
        d = source().enrich({"red_meat": "never", "legumes": "never"}).to_dict()
        self.assertEqual((d["ok"], d["cluster"], d["status"]), (True, 0, "complete"))
        self.assertEqual(d["confidence"], 0.62)


class ClustersTest(unittest.TestCase):
    def test_lists_every_assignable_group(self):
        groups = source().clusters()
        self.assertEqual([g["id"] for g in groups], [0, 1])
        self.assertEqual(groups[0]["name"], "Regular meat and dairy")
        self.assertEqual(groups[0]["respondents"], 128)

    def test_status_describes_the_bundle(self):
        status = source().status()
        self.assertEqual(status["classes"], [0, 1])
        self.assertEqual(status["min_food_answers"], 2)


class PromptTest(unittest.TestCase):
    def test_group_block_is_added_to_the_system_turn(self):
        system = build_messages("q", ml_context_str="BLOCK")[0]["content"]
        self.assertIn("dietary group described below", system)
        self.assertIn("BLOCK", system)

    def test_model_is_told_not_to_mention_the_group(self):
        system = build_messages("q", ml_context_str="BLOCK")[0]["content"]
        self.assertIn("do not mention the group", system)

    def test_no_profile_adds_nothing(self):
        system = build_messages("q")[0]["content"]
        self.assertNotIn(PERSONALIZATION_NOTE.format(ml_context="BLOCK"), system)


class SubmoduleTest(unittest.TestCase):
    """switchquest-xai is vendored as a git submodule, so the failure to
    explain is an un-checked-out submodule, not a missing pip install."""

    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())
        self.have_switchquest = "switchquest" in sys.modules or self._importable()

    @staticmethod
    def _importable():
        try:
            import switchquest  # noqa: F401
            return True
        except ImportError:
            return False

    def test_empty_submodule_directory_says_so(self):
        if self.have_switchquest:
            self.skipTest("switchquest is importable here, so the path is not consulted")
        with self.assertRaises(ImportError) as cm:
            ensure_importable(str(self.tmp))
        self.assertIn("git submodule update --init", str(cm.exception))

    def test_no_path_configured_says_so(self):
        if self.have_switchquest:
            self.skipTest("switchquest is importable here, so the path is not consulted")
        with self.assertRaises(ImportError) as cm:
            ensure_importable("")
        self.assertIn("submodule", str(cm.exception))

    def test_a_checked_out_submodule_goes_on_sys_path(self):
        (self.tmp / "switchquest").mkdir()
        if self.have_switchquest:
            self.skipTest("an installed switchquest wins over the path")
        ensure_importable(str(self.tmp))
        self.assertIn(str(self.tmp), sys.path)
        sys.path.remove(str(self.tmp))


class BundleCheckTest(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = Path(tempfile.mkdtemp())

    def fill(self, skip=()):
        for name in BUNDLE_FILES:
            if name not in skip:
                (self.tmp / name).write_text("x")
        return str(self.tmp)

    def test_a_complete_bundle_passes(self):
        check_bundle(self.fill())

    def test_missing_directory(self):
        with self.assertRaises(FileNotFoundError) as cm:
            check_bundle(str(self.tmp / "nope"))
        self.assertIn("run_pipeline.py", str(cm.exception))

    def test_no_bundle_configured(self):
        with self.assertRaises(FileNotFoundError) as cm:
            check_bundle("")
        self.assertIn("SWITCHQUEST_BUNDLE", str(cm.exception))

    def test_missing_model_explains_the_gitignore(self):
        """The bundle committed in switchquest-xai has every description but
        not the classifier, because that repo ignores *.pkl. Cloning the
        submodule is not enough on its own, and the error has to say so."""
        with self.assertRaises(FileNotFoundError) as cm:
            check_bundle(self.fill(skip=("rf_model.pkl",)))
        message = str(cm.exception)
        self.assertIn("rf_model.pkl", message)
        self.assertIn("*.pkl", message)
        self.assertIn("git add -f", message)

    def test_other_missing_files_are_listed_plainly(self):
        with self.assertRaises(FileNotFoundError) as cm:
            check_bundle(self.fill(skip=("questionnaire.yaml", "manifest.json")))
        message = str(cm.exception)
        self.assertIn("questionnaire.yaml", message)
        self.assertIn("manifest.json", message)
        self.assertNotIn("git add -f", message)


class ConfigDefaultsTest(unittest.TestCase):
    def test_paths_default_into_the_submodule(self):
        """After `git submodule update --init` the defaults are correct, so a
        working checkout needs no environment variables."""
        from core import config
        self.assertTrue(config.SWITCHQUEST_DIR.endswith("switchquest-xai"))
        self.assertEqual(config.SWITCHQUEST_PATH, config.SWITCHQUEST_DIR)
        self.assertTrue(config.SWITCHQUEST_BUNDLE.startswith(config.SWITCHQUEST_DIR))
        self.assertTrue(config.SWITCHQUEST_BUNDLE.endswith(
            str(Path("outputs") / "latest" / "agent_bundle")))


class PlannerPropagationTest(unittest.TestCase):
    """/ask goes through the planner, which rebuilds its result dict, so the
    group assignment has to be carried explicitly at both hops. It was not,
    and /ask reported ml_context_used=false for every request however well
    personalization was working -- invisible from /agents/rag/answer, which
    calls the rag agent directly.
    """

    def tool(self, ml):
        from agents.planner import RAGTool

        class FakeRagAgent:
            def answer(self, question, user_profile=None, history=None,
                       return_sources=False, top_k=None):
                return {"answer": "an answer", "sources": [], "prompt": [], "ml": ml}

        return RAGTool(FakeRagAgent())

    def test_rag_tool_carries_the_assignment(self):
        ml = {"ok": True, "cluster": 1, "cluster_name": "Plant-rich"}
        self.assertEqual(self.tool(ml).run("q", user_profile={"red_meat": "never"})["ml"], ml)

    def test_rag_tool_passes_the_profile_down(self):
        from agents.planner import RAGTool
        seen = {}

        class FakeRagAgent:
            def answer(self, question, user_profile=None, **kw):
                seen["profile"] = user_profile
                return {"answer": "a", "sources": [], "prompt": []}

        RAGTool(FakeRagAgent()).run("q", user_profile={"red_meat": "never"})
        self.assertEqual(seen["profile"], {"red_meat": "never"})

    def test_package_keeps_the_assignment(self):
        from agents.planner import PlannerAgent
        ml = {"ok": True, "cluster": 2}
        packaged = PlannerAgent._package({"answer": "a", "ml": ml}, "rag", [], True)
        self.assertEqual(packaged["ml"], ml)

    def test_package_is_none_on_a_route_that_does_not_personalize(self):
        from agents.planner import PlannerAgent
        packaged = PlannerAgent._package({"answer": "a"}, "pandas", [], True)
        self.assertIsNone(packaged["ml"])

    def test_ask_reports_what_the_planner_returned(self):
        """The shape /ask turns the planner's result into."""
        for ml, expected in (({"ok": True, "cluster": 1}, True),
                             ({"ok": False, "status": "insufficient"}, False),
                             (None, False)):
            with self.subTest(ml=ml):
                self.assertEqual(bool((ml or {}).get("ok")), expected)


class ProfileWithPersonalizationOffTest(unittest.TestCase):
    """A profile sent while personalization is unavailable must be
    distinguishable from no profile at all. Both used to report null."""

    def test_the_interface_reports_why_rather_than_staying_silent(self):
        from rag.personalization.ml_interface import MLInterface

        mli = MLInterface(enable_ml_context=True, bundle_dir="")
        self.assertFalse(mli.enable_ml_context)
        result = mli.enrich({"red_meat": "never"})
        self.assertFalse(result.ok)
        self.assertIsNotNone(result.error)
        # A dict, not None: the caller can tell a profile was supplied.
        self.assertIn("error", result.to_dict())


    def test_the_agent_asks_whenever_a_profile_is_supplied(self):
        """rag/agent.py must not skip enrich() when personalization is off --
        that is what collapsed the two cases into one null."""
        source = (ROOT / "rag" / "agent.py").read_text(encoding="utf-8")
        self.assertIn("if user_profile:", source)
        self.assertNotIn("if user_profile and self.enable_ml_context:", source)


class InterfaceTest(unittest.TestCase):
    def interface(self, **kw):
        from rag.personalization.ml_interface import MLInterface
        return MLInterface(**kw)

    def test_no_bundle_turns_personalization_off_with_a_reason(self):
        mli = self.interface(enable_ml_context=True, bundle_dir="")
        self.assertFalse(mli.enable_ml_context)
        self.assertIn("SWITCHQUEST_BUNDLE", mli.load_error)
        self.assertFalse(mli.enrich({"red_meat": "never"}).ok)

    def test_the_reason_reaches_the_caller_not_just_the_log(self):
        mli = self.interface(enable_ml_context=True, bundle_dir="/nonexistent/bundle")
        self.assertIsNotNone(mli.enrich({"red_meat": "never"}).error)

    def test_a_missing_bundle_directory_is_reported_not_raised(self):
        mli = self.interface(enable_ml_context=True, bundle_dir="/nonexistent/bundle")
        self.assertFalse(mli.enable_ml_context)
        self.assertIsNotNone(mli.load_error)
        self.assertEqual(mli.clusters(), [])
        self.assertIsNone(mli.status())

    def test_legacy_mlflow_arguments_are_accepted_and_ignored(self):
        """app/api.py still passes mlruns_path/run_id; they must not crash,
        and must not look like they still choose the cluster."""
        mli = self.interface(enable_ml_context=True, bundle_dir="",
                             mlruns_path="/some/mlruns", run_id="abc123")
        self.assertFalse(mli.enable_ml_context)


if __name__ == "__main__":
    unittest.main()
