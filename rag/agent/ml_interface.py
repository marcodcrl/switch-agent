from typing import Optional, Dict, Any
from rag.user_context_enricher import UserContextEnricher
from rag.agent.profile_mapper import map_api_profile_to_survey

class MLInterface:
    """
    Interfaccia per la gestione del contesto ML (UserContextEnricher).
    Gestisce il caricamento da MLflow o path locali e la generazione del contesto.
    """
    
    def __init__(
        self,
        enable_ml_context: bool = True,
        mlruns_path: Optional[str] = None,
        run_id: Optional[str] = None
    ):
        self.enable_ml_context = enable_ml_context
        self.enricher = None
        
        if enable_ml_context:
            self._load_enricher(mlruns_path, run_id)

    def _load_enricher(self, mlruns_path: Optional[str], run_id: Optional[str]):
        try:
            # Se forniti path e run_id, carica da MLflow
            if mlruns_path and run_id:
                print(f"📦 Loading ML context enricher from MLflow (run: {run_id})...")
                self.enricher = UserContextEnricher.from_mlflow(mlruns_path, run_id)
            else:
                # Fallback ai path locali standard
                self.enricher = UserContextEnricher(
                    rf_model_path="models/rf_model.pkl",
                    rf_features_path="models/rf_features.pkl",
                    kmeans_model_path="models/kmeans_model.pkl",
                    cluster_profiles_path="models/cluster_profiles.json"
                )
            print("✅ ML context enricher loaded successfully")
        except Exception as e:
            print(f"⚠️ ML enricher not available: {e}")
            self.enable_ml_context = False

    def generate_context_string(self, user_profile: Dict[str, Any]) -> str:
        """
        Genera una stringa di contesto ML a partire dal profilo utente.
        """
        if not self.enricher or not self.enable_ml_context:
            return ""
            
        try:
            # Mappa il profilo API nel formato richiesto dal preprocessor
            survey_mapped = map_api_profile_to_survey(user_profile)
            
            # Utilizza la pipeline di arricchimento end-to-end
            context = self.enricher.enrich_from_raw_survey(survey_mapped)
            return context.to_prompt_string()
        except Exception as e:
            print(f"⚠️ ML context generation failed: {e}")
            # Fallback a info base se il preprocessing fallisce
            age = user_profile.get('age')
            diet = user_profile.get('diet')
            return f"User context: Age {age}, Diet {diet}"
