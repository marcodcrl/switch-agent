"""User personalization: which dietary group a user belongs to, and the text
that puts into the prompt.

The clustering itself lives in switchquest-xai. This package is the seam:
`MLInterface` loads that project's agent bundle and `SwitchQuestSource`
translates between this app's profile shapes and its questionnaire.

`enricher`, `entities` and `preprocessing` are the previous, local
implementation. They are no longer on the request path -- they loaded the
classifier straight from mlruns and skipped the feature scaling it was
trained with, so the group they returned was wrong for roughly one user in
five. They are left in place for reference and are NOT imported here, so this
package stays importable without the ML extras.
"""
from rag.personalization.ml_interface import EnrichmentResult, MLInterface
from rag.personalization.profile_mapper import map_api_profile_to_survey
from rag.personalization.switchquest_source import ClusterContext, SwitchQuestSource

__all__ = [
    "MLInterface",
    "EnrichmentResult",
    "ClusterContext",
    "SwitchQuestSource",
    "map_api_profile_to_survey",
]
