"""Cluster context from switchquest-xai.

switchquest-xai owns the clustering: it trains the model, computes the SHAP
explanations and the emission index, and writes an *agent bundle* holding the
classifier, the questionnaire and one card per cluster. This module is the
adapter that lets switch-agent use that bundle, so there is one implementation
of "which group is this user in", not two.

    source = SwitchQuestSource(bundle_dir)
    result = source.enrich(user_profile)   # -> cluster, card, prompt block

switchquest-xai is vendored as a git submodule, so the defaults in
`core.config` already point at it and there is nothing to install. The bundle
it carries is complete except for `rf_model.pkl`, which that repository's
`.gitignore` excludes (`*.pkl`); see `check_bundle`. Without a usable bundle
personalization stays off and says why.

Why this replaced the local enricher: the previous code loaded the classifier
straight from mlruns and looked for the feature scaler at `scaler.pkl`, while
the training run writes `scalers.pkl`. The path never matched, so the model
was handed raw ordinals where it expects scaled ones and returned a
confident, wrong cluster for about one user in five. switchquest applies the
scaling itself (`preprocessing.json`), which is the real fix: the code that
trains the model also prepares the input for it.
"""
import os
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from rag.personalization.reference_diet import default_reference_diet
from rag.personalization.user_fields import default_user_fields


def _norm_key(value: Any) -> str:
    """Compare question keys ignoring case and runs of whitespace.

    Survey column names carry stray trailing spaces ("... how often? ") and
    the same question reaches us as a column name, a question text or a
    questionnaire id depending on the caller.
    """
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


# Everything AgentService opens. Checked up front so a half-populated bundle
# names what is missing instead of failing on whichever file it reaches first.
BUNDLE_FILES = (
    "manifest.json",
    "preprocessing.json",
    "agent_settings.json",
    "climate_reference.json",
    "climate_reference.npz",
    "agent_cluster_cards.json",
    "agent_climate_knowledge.json",
    "prompt_template.txt",
    "questionnaire.yaml",
    "rf_model.pkl",
)


def ensure_importable(repo_path: Optional[str] = None) -> None:
    """Make `switchquest` importable.

    It is vendored as a git submodule, so the usual case is adding that
    directory to sys.path -- no installation step. An installed copy wins if
    there is one.
    """
    try:
        import switchquest  # noqa: F401
        return
    except ImportError:
        pass
    if not repo_path:
        raise ImportError(
            "switchquest is not importable and no path was configured. It is a git "
            "submodule of this repository: run `git submodule update --init`."
        )
    if not os.path.isdir(os.path.join(repo_path, "switchquest")):
        raise ImportError(
            f"{repo_path} does not contain the switchquest package. If that is the "
            "submodule, it has not been checked out: run `git submodule update --init`."
        )
    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)


def check_bundle(bundle_dir: str) -> None:
    """Fail early, and specifically, on an unusable bundle."""
    if not bundle_dir:
        raise FileNotFoundError("No bundle directory configured (SWITCHQUEST_BUNDLE).")
    if not os.path.isdir(bundle_dir):
        raise FileNotFoundError(
            f"No agent bundle at {bundle_dir}. Build it in switchquest-xai with "
            "`python scripts/run_pipeline.py`, or set SWITCHQUEST_BUNDLE to one."
        )
    missing = [name for name in BUNDLE_FILES if not os.path.exists(os.path.join(bundle_dir, name))]
    if not missing:
        return
    message = f"Incomplete agent bundle at {bundle_dir}: missing {', '.join(missing)}."
    if missing == ["rf_model.pkl"]:
        # The common one: switchquest-xai's .gitignore excludes *.pkl, so the
        # bundle it commits carries every description but not the classifier.
        # Cloning the submodule is therefore not enough on its own.
        message += (
            " Everything but the classifier is committed -- switchquest-xai ignores *.pkl, "
            "so rf_model.pkl is not in the submodule. Copy it in from a pipeline run, or "
            "track it there with `git add -f outputs/latest/agent_bundle/rf_model.pkl`."
        )
    raise FileNotFoundError(message)


@dataclass
class ClusterContext:
    """One classified user: the group, how sure we are, and the prompt block."""

    ok: bool
    status: str = "unavailable"          # complete | partial | insufficient | unavailable
    context: str = ""                    # the text appended to the system prompt
    cluster: Optional[int] = None
    cluster_name: Optional[str] = None
    cluster_description: Optional[str] = None
    confidence: Optional[float] = None
    alternative: Optional[Dict[str, Any]] = None
    rdei: Optional[float] = None
    drivers: List[Dict[str, Any]] = field(default_factory=list)
    answered: int = 0
    missing_required: List[str] = field(default_factory=list)
    unmapped_keys: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ok": self.ok,
            "status": self.status,
            "cluster": self.cluster,
            "cluster_name": self.cluster_name,
            "confidence": round(self.confidence, 3) if self.confidence is not None else None,
            "alternative": self.alternative,
            "rdei": self.rdei,
            "answered": self.answered,
            "missing_required": self.missing_required,
            "unmapped_keys": self.unmapped_keys,
            "warnings": self.warnings,
            "error": self.error,
        }


class SwitchQuestSource:
    """Wraps switchquest's AgentService for switch-agent's prompt."""

    def __init__(self, bundle_dir: str, repo_path: Optional[str] = None,
                 include_levers: bool = True, max_drivers: int = 3,
                 max_chars: int = 0):
        ensure_importable(repo_path)
        check_bundle(bundle_dir)
        from switchquest.agent.service import AgentService

        self.bundle_dir = bundle_dir
        self.service = AgentService(bundle_dir)
        self.include_levers = include_levers
        self.max_drivers = max_drivers
        self.max_chars = max_chars
        self._index = self._build_index()
        # The user's own answers (age, gender, country, motivations...) shown below the group.
        # Which ones is set in core/prompt_user_fields.yaml.
        self.user_fields = default_user_fields()
        # The SWITCH reference diet, adapted to the user's age and gender (core/reference_diets.yaml).
        self.reference_diet = default_reference_diet()

    # -- mapping incoming profiles to questionnaire answers -----------------

    def _build_index(self) -> Dict[str, str]:
        """Every spelling of a question we accept -> its questionnaire id.

        A profile may arrive keyed by questionnaire id ("red_meat"), by the
        survey column ("How often do you eat red meat (beef, lamb, pork)?"),
        by the question text, or by this app's own short API names ("diet").
        """
        index: Dict[str, str] = {}

        def put(key: Any, qid: str) -> None:
            k = _norm_key(key)
            if k:
                index.setdefault(k, qid)

        for question in self.service.q.questions:
            qid = question["id"]
            put(qid, qid)
            put(question.get("text"), qid)
            put(question.get("column"), qid)
            for option in question.get("options", []):
                # Multi-select questions have no `column`; each option carries
                # "<question column>_OPTION_<label>".
                option_column = option.get("option_column")
                if option_column and "_OPTION_" in option_column:
                    put(option_column.split("_OPTION_")[0], qid)

        try:
            from rag.personalization.profile_mapper import _FIELD_MAP
        except ImportError:  # pragma: no cover
            _FIELD_MAP = {}
        for api_key, survey_key in _FIELD_MAP.items():
            qid = index.get(_norm_key(survey_key))
            if qid:
                put(api_key, qid)
        return index

    def to_answers(self, user_profile: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
        """Translate a user profile into questionnaire answers.

        Returns (answers, unmapped_keys). Unmapped keys are not an error: the
        agent deliberately ignores demographics (age, gender, income), which a
        platform profile usually carries.
        """
        answers: Dict[str, Any] = {}
        unmapped: List[str] = []
        flat: Dict[str, Any] = {}
        for key, value in (user_profile or {}).items():
            if key == "servings_per_week" and isinstance(value, dict):
                flat.update(value)
            else:
                flat[key] = value

        for key, value in flat.items():
            qid = self._index.get(_norm_key(key))
            if qid is None:
                unmapped.append(key)
                continue
            if value in (None, "", []):
                continue
            answers.setdefault(qid, value)
        return answers, unmapped

    # -- the prompt block ---------------------------------------------------

    def render(self, profile: Dict[str, Any], about_user: str = "", reference: str = "") -> str:
        """The group block appended to the system prompt.

        Built from switchquest's own cluster card so the wording stays in step
        with the pipeline that produced it.

        Sections are emitted with a priority and, when `max_chars` is set, the
        least important are dropped until the block fits. A small model has
        little context to spare once the retrieved passages are in, and a
        block that silently pushes them out is worse than a shorter one.
        """
        sections = self._sections(profile, about_user, reference)
        text = "\n\n".join(body for _, body in sections)
        if not self.max_chars or len(text) <= self.max_chars:
            return text
        kept = sorted(sections, key=lambda item: item[0])
        while len(kept) > 1 and len("\n\n".join(b for _, b in kept)) > self.max_chars:
            kept.pop()                                   # drop the least important
        order = [body for _, body in sections if any(body is b for _, b in kept)]
        return "\n\n".join(order)

    def _sections(self, profile: Dict[str, Any], about_user: str = "",
                  reference: str = "") -> List[Tuple[int, str]]:
        """(priority, text) in reading order; priority 1 is kept longest."""
        cluster = profile["cluster"]
        card = self.service.cards.get(f"cluster_{cluster['id']}")
        probability = cluster.get("probability")
        header = f"Group: {cluster['name']} (cluster {cluster['id']}"
        if probability is not None:
            header += f", probability {float(probability):.0%}"
        header += ")"
        parts: List[Tuple[int, str]] = [(1, header)]
        if about_user:
            parts.append((1, about_user))
        if reference:
            parts.append((2, reference))

        alternative = cluster.get("alternative")
        if alternative:
            parts.append((3,
                f"This is not clear-cut: {alternative['name']} is a close second "
                f"({float(alternative['probability']):.0%}). Prefer advice that suits both."))

        if profile.get("status") == "partial":
            missing = ", ".join(profile.get("missing_required") or [])
            parts.append((4, f"Some answers are missing ({missing}), so the group is an estimate."))

        if card:
            notes = card.get("notes")
            if notes:
                parts.append((1, f"How to talk to this group: {notes}"))
            parts.append((5, "Typical of this group:\n" + self.service.prompts.render_card(card)))
            if self.include_levers:
                cut, cost = self._render_levers(card)
                if cut:
                    parts.append((2, "Changes that would cut this group's food emissions most:\n" + cut))
                if cost:
                    parts.append((3, "Changes with a small climate cost, worth making for health:\n" + cost))

        rdei = (profile.get("rdei") or {}).get("point")
        if rdei is not None:
            parts.append((6,
                f"This user's estimated diet emissions index: {float(rdei):.2f} "
                "(1.00 = the survey average)."))

        drivers = profile.get("assignment_drivers") or []
        if drivers:
            lines = [f"- {d['item']}: {d['answer']}" for d in drivers[: self.max_drivers]]
            parts.append((3, "Their answers that most place them in this group:\n" + "\n".join(lines)))

        return parts

    def about_user(self, user_profile: Dict[str, Any]) -> str:
        """The user's own answers listed in core/prompt_user_fields.yaml, as prompt text."""
        fields = getattr(self, "user_fields", None) or default_user_fields()
        return fields.render(user_profile)

    def reference_text(self, user_profile: Dict[str, Any]) -> str:
        """The SWITCH reference diet with the adaptations matching the user (core/reference_diets.yaml)."""
        diet = getattr(self, "reference_diet", None) or default_reference_diet()
        return diet.render(user_profile)

    def _render_levers(self, card: Dict[str, Any]) -> Tuple[str, str]:
        """(levers that cut emissions, levers that raise them), as prompt lines.

        A scenario can raise emissions -- e.g. eating more fruit and vegetables -- and must
        not be listed under "cut". Cards without a `levers` list fall back to switchquest's
        own rendering.
        """
        levers = card.get("levers")
        if not isinstance(levers, list):
            text = self.service.prompts.render_levers(card)
            return ("" if not text or "no scenario" in text else text), ""

        def pct(x: float, ref: float) -> str:
            return f"{x:+.0f}%" if abs(ref) >= 5 else f"{x:+.1f}%"

        def line(lv: Dict[str, Any]) -> str:
            e = float(lv["effect_pct"])
            text = f"- {lv['label']}: {pct(e, e)} of the cluster's estimated emissions"
            interval = lv.get("interval_5_95")
            if interval:
                text += f" (5-95%: {pct(float(interval[0]), e)} to {pct(float(interval[1]), e)})"
            return text

        shown = [lv for lv in levers if abs(float(lv.get("effect_pct", 0))) >= 0.5]
        cut = [line(lv) for lv in shown if float(lv["effect_pct"]) < 0]
        cost = [line(lv) for lv in shown if float(lv["effect_pct"]) > 0]
        return "\n".join(cut), "\n".join(cost)

    # -- the entry point ----------------------------------------------------

    def enrich(self, user_profile: Dict[str, Any], user_id: Optional[str] = None) -> ClusterContext:
        answers, unmapped = self.to_answers(user_profile)
        try:
            profile = self.service.build_profile(answers, user_id=user_id)
        except Exception as e:  # a malformed profile must not take the answer down
            return ClusterContext(ok=False, error=f"{type(e).__name__}: {e}", unmapped_keys=unmapped)

        status = profile.get("status", "complete")
        common = {
            "status": status,
            "answered": len(answers),
            "missing_required": profile.get("missing_required") or [],
            "unmapped_keys": unmapped,
            "warnings": profile.get("warnings") or [],
        }
        if status == "insufficient" or not profile.get("cluster"):
            # Too few food-frequency answers to place them in a group. Say so
            # rather than inventing one; the caller falls back to a generic answer.
            return ClusterContext(
                ok=False,
                error=f"profile is {status}: {self.service.q.min_food_answers} food-frequency "
                      "answers are needed to assign a group",
                **common,
            )

        cluster = profile["cluster"]
        card = self.service.cards.get(f"cluster_{cluster['id']}") or {}
        return ClusterContext(
            ok=True,
            context=self.render(profile, self.about_user(user_profile), self.reference_text(user_profile)),
            cluster=int(cluster["id"]),
            cluster_name=cluster.get("name"),
            cluster_description=card.get("notes") or cluster.get("name"),
            confidence=float(cluster["probability"]) if cluster.get("probability") is not None else None,
            alternative=cluster.get("alternative"),
            rdei=(profile.get("rdei") or {}).get("point"),
            drivers=profile.get("assignment_drivers") or [],
            **common,
        )

    # -- diagnostics --------------------------------------------------------

    def clusters(self) -> List[Dict[str, Any]]:
        names = self.service.settings.get("cluster_names", {})
        out = []
        for cluster_id in self.service.classes:
            card = self.service.cards.get(f"cluster_{cluster_id}") or {}
            out.append({
                "id": cluster_id,
                "name": names.get(str(cluster_id), f"Cluster {cluster_id}"),
                "respondents": card.get("n_respondents"),
                "share_of_sample_pct": card.get("share_of_sample_pct"),
                "rdei_median": (card.get("rdei") or {}).get("median"),
                "description": self.service.prompts.render_card(card) if card else None,
            })
        return out

    def status(self) -> Dict[str, Any]:
        manifest = self.service.manifest
        return {
            "bundle": self.bundle_dir,
            "created_utc": manifest.get("created_utc"),
            "knowledge_version": manifest.get("knowledge_version"),
            "classes": self.service.classes,
            "questionnaire_version": self.service.q.version,
            "min_food_answers": self.service.q.min_food_answers,
            "required_questions": self.service.q.food_ids,
        }
