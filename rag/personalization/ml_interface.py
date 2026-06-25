import os
from typing import Any, Dict, Optional

from core.config import MODELS_DIR
from rag.personalization.enricher import UserContextEnricher
from rag.personalization.profile_mapper import map_api_profile_to_survey


class MLInterface:
    """Loads the UserContextEnricher (from MLflow or local fallback paths)
    and turns a user profile into a personalization context string.
    """

    def __init__(
        self,
        enable_ml_context: bool = True,
        mlruns_path: Optional[str] = None,
        run_id: Optional[str] = None,
    ):
        self.enable_ml_context = enable_ml_context
        self.enricher = None

        if enable_ml_context:
            self._load_enricher(mlruns_path, run_id)

    def _load_enricher(self, mlruns_path: Optional[str], run_id: Optional[str]):
        try:
            if mlruns_path and run_id:
                print(f"📦 Loading ML context enricher from MLflow (run: {run_id})...")
                self.enricher = UserContextEnricher.from_mlflow(mlruns_path, run_id)
            else:
                self.enricher = UserContextEnricher(
                    rf_model_path=os.path.join(MODELS_DIR, "rf_model.pkl"),
                    rf_features_path=os.path.join(MODELS_DIR, "rf_features.pkl"),
                    kmeans_model_path=os.path.join(MODELS_DIR, "kmeans_model.pkl"),
                    cluster_profiles_path=os.path.join(MODELS_DIR, "cluster_profiles.json"),
                )
            print("✅ ML context enricher loaded successfully")
        except Exception as e:
            print(f"⚠️ ML enricher not available: {e}")
            self.enable_ml_context = False

    def generate_context_string(self, user_profile: Dict[str, Any]) -> str:
        """Generate an ML personalization context string from a user profile."""
        if not self.enricher or not self.enable_ml_context:
            return ""

        try:
            survey_mapped = map_api_profile_to_survey(user_profile)
            context = self.enricher.enrich_from_raw_survey(survey_mapped)
            return context.to_prompt_string()
        except Exception as e:
            print(f"⚠️ ML context generation failed: {e}")
            age = user_profile.get('age')
            diet = user_profile.get('diet')
            return f"User context: Age {age}, Diet {diet}"
