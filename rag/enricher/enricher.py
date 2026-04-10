import joblib
import pandas as pd
import numpy as np
import json
import os
import glob
from pathlib import Path
from typing import Dict, List, Optional, Any

from rag.enricher.entities import UserContext, ClusterInsights
from rag.enricher.preprocessor import SurveyPreprocessor

class UserContextEnricher:
    """
    Carica modelli ML e arricchisce il contesto utente
    per informare il prompt dell'agente AI.
    """
    
    def __init__(
        self,
        rf_model_path: str = "rf_model.pkl",
        rf_features_path: str = "rf_features.pkl",
        kmeans_model_path: str = "kmeans_model.pkl",
        cluster_profiles_path: Optional[str] = None,
        imputer_path: Optional[str] = None,
        scaler_path: Optional[str] = None,
        preprocessing_spec_path: Optional[str] = None
    ):
        self.rf_model = joblib.load(rf_model_path)
        self.feature_names = joblib.load(rf_features_path)
        try:
            self.kmeans_model = joblib.load(kmeans_model_path)
        except:
            self.kmeans_model = None
        
        # Carica preprocessor se disponibile
        self.preprocessor = None
        if preprocessing_spec_path and Path(preprocessing_spec_path).exists():
            self.preprocessor = SurveyPreprocessor(preprocessing_spec_path)
        
        # Carica profili cluster
        self.cluster_profiles = {}
        if cluster_profiles_path and Path(cluster_profiles_path).exists():
            if cluster_profiles_path.endswith('.txt'):
                with open(cluster_profiles_path, 'r') as f:
                    text = f.read()
                text = text.strip().replace("```json", "").replace("```", "")
                data = json.loads(text)
            else:
                with open(cluster_profiles_path, 'r') as f:
                    data = json.load(f)
            
            if isinstance(data, list):
                self.cluster_profiles = {str(item.get('id')): item for item in data}
            else:
                self.cluster_profiles = data
        
        self.imputer = joblib.load(imputer_path) if imputer_path and Path(imputer_path).exists() else None
        self.scaler = joblib.load(scaler_path) if scaler_path and Path(scaler_path).exists() else None
        self._feature_importance = None

    @classmethod
    def from_mlflow(cls, mlruns_path: str, run_id: str):
        search_pattern = os.path.join(mlruns_path, "**", run_id, "artifacts")
        artifact_dirs = glob.glob(search_pattern, recursive=True)
        
        if not artifact_dirs:
            raise FileNotFoundError(f"Could not find artifacts for run_id {run_id} in {mlruns_path}")
        
        artifacts_path = artifact_dirs[0]
        paths = {
            "rf_model_path": os.path.join(artifacts_path, "rf_model.pkl"),
            "rf_features_path": os.path.join(artifacts_path, "rf_features.pkl"),
            "kmeans_model_path": os.path.join(artifacts_path, "kmeans_model.pkl"),
            "cluster_profiles_path": os.path.join(artifacts_path, "llm_report.txt"),
            "imputer_path": os.path.join(artifacts_path, "imputer.pkl"),
            "scaler_path": os.path.join(artifacts_path, "scaler.pkl"),
            "preprocessing_spec_path": os.path.join(artifacts_path, "preprocessing_spec.json")
        }
        
        if not os.path.exists(paths["preprocessing_spec_path"]):
            local_spec = os.path.join(os.getcwd(), "models", "preprocessing_spec.json")
            if os.path.exists(local_spec):
                paths["preprocessing_spec_path"] = local_spec

        required = ["rf_model_path", "rf_features_path"]
        for req in required:
            if not os.path.exists(paths[req]):
                raise FileNotFoundError(f"Required artifact {req} not found at {paths[req]}")
        
        return cls(**paths)
    
    def predict_cluster(self, user_features: pd.DataFrame) -> tuple[int, float]:
        user_features = user_features[self.feature_names]
        probas = self.rf_model.predict_proba(user_features)[0]
        predicted_cluster = self.rf_model.predict(user_features)[0]
        
        try:
            class_idx = np.where(self.rf_model.classes_ == predicted_cluster)[0][0]
            confidence = probas[class_idx]
        except (IndexError, ValueError):
            confidence = 0.0
        
        return int(predicted_cluster), float(confidence)
    
    def get_top_features(self, user_features: pd.DataFrame, n_top: int = 5) -> Dict[str, float]:
        user_features = user_features[self.feature_names]
        if self._feature_importance is None:
            self._feature_importance = self.rf_model.feature_importances_
        
        feature_scores = {}
        for i, feat in enumerate(self.feature_names):
            value = user_features.iloc[0][feat]
            if not pd.isna(value):
                feature_scores[feat] = float(value)
        
        sorted_features = sorted(feature_scores.items(), key=lambda x: abs(x[1]), reverse=True)[:n_top]
        return dict(sorted_features)
    
    def get_cluster_insights(self, cluster_id: int) -> Optional[ClusterInsights]:
        key = str(cluster_id)
        if key in self.cluster_profiles:
            profile = self.cluster_profiles[key]
            pattern = profile.get('pattern') or profile.get('description') or profile.get('name') or 'Unknown pattern'
            return ClusterInsights(
                cluster_id=cluster_id,
                cluster_size=profile.get('size', 0),
                dominant_features=profile.get('dominant_features', {}),
                dietary_pattern=pattern
            )
        return None
    
    def enrich_context(self, user_data: Dict[str, Any], user_features: pd.DataFrame) -> UserContext:
        processed_features = user_features.copy()
        missing_cols = [c for c in self.feature_names if c not in processed_features.columns]
        if missing_cols:
            for col in missing_cols:
                processed_features[col] = np.nan
        
        if self.imputer is not None:
            processed_features[self.feature_names] = self.imputer.transform(processed_features[self.feature_names])
        if self.scaler is not None:
            processed_features[self.feature_names] = self.scaler.transform(processed_features[self.feature_names])

        cluster, confidence = self.predict_cluster(processed_features)
        top_features = self.get_top_features(processed_features)
        insights = self.get_cluster_insights(cluster)
        
        return UserContext(
            user_id=user_data.get('id', 'unknown'),
            predicted_cluster=cluster,
            cluster_confidence=confidence,
            age=user_data.get('age'),
            diet_type=user_data.get('diet'),
            health_conditions=user_data.get('health_conditions'),
            willing_to_change=user_data.get('willing_to_change'),
            local_score=user_data.get('local_score', 0),
            ultra_processed_score=user_data.get('ultra_processed_score', 0),
            top_predictive_features=top_features,
            cluster_insights=insights
        )

    def enrich_from_raw_survey(self, raw_survey: Dict[str, Any]) -> UserContext:
        if self.preprocessor is None:
            raise ValueError("Preprocessor not initialized. Provide preprocessing_spec.json")
            
        user_features = self.preprocessor.preprocess(raw_survey, self.feature_names)
        user_data = {
            'id': raw_survey.get('id', 'anonymous'),
            'age': raw_survey.get('Age'),
            'diet': raw_survey.get('Do you follow a specific diet? (you can select more than one option) '),
            'health_conditions': raw_survey.get('Do you have one or more of the following health conditions? (you can select more than one option)'),
            'willing_to_change': raw_survey.get('Would you be willing to change your diet for environmental reasons?'),
            'local_score': raw_survey.get('local_score', 0),
            'ultra_processed_score': raw_survey.get('ultra_processed_score', 0)
        }
        return self.enrich_context(user_data, user_features)
