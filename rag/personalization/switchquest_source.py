"""Cluster context from switchquest-xai.

switchquest-xai owns the clustering: it trains the model, computes the SHAP
explanations and the emission index, and writes an *agent bundle* holding the
classifier, the questionnaire and one card per cluster. This module is the
adapter that lets switch-agent use that bundle, so there is one implementation
of "which group is this user in", not two.

    source = SwitchQuestSource(bundle_dir)
    result = source.enrich(user_profile)   # -> cluster, card, prompt block

The bundle is produced by switchquest-xai's `scripts/run_pipeline.py` and is
not in either repository (the survey responses come from the SWITCH Data
Lake). Point `SWITCHQUEST_BUNDLE` at it; without it personalization stays off
and says so.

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


def _norm_key(value: Any) -> str:
    """Compare question keys ignoring case and runs of whitespace.

    Survey column names carry stray trailing spaces ("... how often? ") and
    the same question reaches us as a column name, a question text or a
    questionnaire id depending on the caller.
    """
    if value is None:
        return ""
    return " ".join(str(value).strip().lower().split())


def ensure_importable(repo_path: Optional[str] = None) -> None:
    """Make `switchquest` importable.

    Normally it is installed (`pip install -e /path/to/switchquest-xai`). When
    it is not, a configured repo path is added to sys.path so a checkout
    sitting next to this one still works.
    """
    try:
        import switchquest  # noqa: F401
        return
    except ImportError:
        pass
    if repo_path and os.path.isdir(repo_path) and repo_path not in sys.path:
        sys.path.insert(0, repo_path)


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
        from switchquest.agent.service import AgentService

        self.bundle_dir = bundle_dir
        self.service = AgentService(bundle_dir)
        self.include_levers = include_levers
        self.max_drivers = max_drivers
        self.max_chars = max_chars
        self._index = self._build_index()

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

    def render(self, profile: Dict[str, Any]) -> str:
        """The group block appended to the system prompt.

        Built from switchquest's own cluster card so the wording stays in step
        with the pipeline that produced it.

        Sections are emitted with a priority and, when `max_chars` is set, the
        least important are dropped until the block fits. A small model has
        little context to spare once the retrieved passages are in, and a
        block that silently pushes them out is worse than a shorter one.
        """
        sections = self._sections(profile)
        text = "\n\n".join(body for _, body in sections)
        if not self.max_chars or len(text) <= self.max_chars:
            return text
        kept = sorted(sections, key=lambda item: item[0])
        while len(kept) > 1 and len("\n\n".join(b for _, b in kept)) > self.max_chars:
            kept.pop()                                   # drop the least important
        order = [body for _, body in sections if any(body is b for _, b in kept)]
        return "\n\n".join(order)

    def _sections(self, profile: Dict[str, Any]) -> List[Tuple[int, str]]:
        """(priority, text) in reading order; priority 1 is kept longest."""
        cluster = profile["cluster"]
        card = self.service.cards.get(f"cluster_{cluster['id']}")
        probability = cluster.get("probability")
        header = f"Group: {cluster['name']} (cluster {cluster['id']}"
        if probability is not None:
            header += f", probability {float(probability):.0%}"
        header += ")"
        parts: List[Tuple[int, str]] = [(1, header)]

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
                # render_levers is a staticmethod on PromptBuilder; reaching it
                # through the service keeps this module free of a second import
                # of switchquest internals.
                levers = self.service.prompts.render_levers(card)
                if levers and "no scenario" not in levers:
                    parts.append((2, "Changes that would cut this group's food emissions most:\n" + levers))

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
            context=self.render(profile),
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
