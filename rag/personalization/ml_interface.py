"""Turns a user profile into the group block that goes into the system prompt.

The clustering lives in switchquest-xai; this is the seam. Every call returns
a ClusterContext saying whether a group was actually assigned, and callers
report that rather than inferring "a profile was supplied, therefore it was
personalized" -- which is how a silently failing enricher used to be reported
as a working one.
"""
from typing import Any, Dict, List, Optional

from core.config import (
    PERSONALIZATION_INCLUDE_LEVERS,
    PERSONALIZATION_MAX_CHARS,
    PERSONALIZATION_MAX_DRIVERS,
    SWITCHQUEST_BUNDLE,
    SWITCHQUEST_PATH,
)
from rag.personalization.switchquest_source import ClusterContext, SwitchQuestSource

# Kept as the public name so the agent/API keep one vocabulary.
EnrichmentResult = ClusterContext


class MLInterface:
    """Loads the switchquest agent bundle and classifies user profiles."""

    def __init__(
        self,
        enable_ml_context: bool = True,
        bundle_dir: Optional[str] = None,
        repo_path: Optional[str] = None,
        **legacy,
    ):
        """`legacy` swallows the old mlruns_path / run_id arguments.

        Those pointed at the local MLflow copy of the classifier, which is no
        longer how the cluster is assigned. They are accepted so existing call
        sites keep working, and reported once so it is obvious they do nothing.
        """
        self.enable_ml_context = enable_ml_context
        self.source: Optional[SwitchQuestSource] = None
        self.load_error: Optional[str] = None
        self.bundle_dir = bundle_dir or SWITCHQUEST_BUNDLE

        stale = [k for k, v in legacy.items() if v]
        if stale:
            print(f"Note: {', '.join(stale)} is no longer used; the cluster comes from "
                  f"the switchquest bundle (SWITCHQUEST_BUNDLE).")

        if enable_ml_context:
            self._load(repo_path or SWITCHQUEST_PATH)

    def _load(self, repo_path: Optional[str]) -> None:
        if not self.bundle_dir:
            self.load_error = (
                "SWITCHQUEST_BUNDLE is not set. Build the bundle with switchquest-xai's "
                "scripts/run_pipeline.py and point SWITCHQUEST_BUNDLE at outputs/latest/agent_bundle."
            )
            print(f"Personalization is OFF: {self.load_error}")
            self.enable_ml_context = False
            return
        try:
            self.source = SwitchQuestSource(
                self.bundle_dir,
                repo_path=repo_path or None,
                include_levers=PERSONALIZATION_INCLUDE_LEVERS,
                max_drivers=PERSONALIZATION_MAX_DRIVERS,
                max_chars=PERSONALIZATION_MAX_CHARS,
            )
            print(f"Personalization ready: {self.source.status()}")
        except Exception as e:
            self.load_error = f"{type(e).__name__}: {e}"
            print(f"Personalization is OFF: {self.load_error}")
            self.source = None
            self.enable_ml_context = False

    # -- used by the agent and the API --------------------------------------

    @property
    def enricher(self):
        """Back-compat alias; truthy when a bundle is loaded."""
        return self.source

    def clusters(self) -> List[Dict[str, Any]]:
        return self.source.clusters() if self.source else []

    def status(self) -> Optional[Dict[str, Any]]:
        return self.source.status() if self.source else None

    def questionnaire(self) -> Optional[Dict[str, Any]]:
        """The questions a profile should answer, for a client that collects them."""
        return self.source.service.questionnaire() if self.source else None

    def enrich(self, user_profile: Dict[str, Any], user_id: Optional[str] = None) -> ClusterContext:
        if not self.source or not self.enable_ml_context:
            return ClusterContext(ok=False, error=self.load_error or "personalization is disabled")
        return self.source.enrich(user_profile, user_id=user_id)

    def generate_context_string(self, user_profile: Dict[str, Any]) -> str:
        """Backwards-compatible string-only entry point."""
        return self.enrich(user_profile).context
