"""
Sistema di arricchimento contesto utente tramite Random Forest
Integrazione con RAGAgent per prompt informati da ML
"""

import joblib
import pandas as pd
import numpy as np
import json
import os
import glob
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict


# ============================================
# DATA CLASSES - Strutture dati tipizzate
# ============================================

@dataclass
class ClusterInsights:
    """Insights dal clustering"""
    cluster_id: int
    cluster_size: int
    dominant_features: Dict[str, float]  # top 5 feature medie del cluster
    dietary_pattern: str  # descrizione interpretativa


@dataclass
class UserContext:
    """Contesto utente completo per il prompt"""
    user_id: str
    predicted_cluster: int
    cluster_confidence: float  # probabilità del cluster predetto
    
    # Profilo base
    age: Optional[int] = None
    diet_type: Optional[str] = None
    health_conditions: Optional[str] = None
    willing_to_change: Optional[str] = None
    
    # Scores
    local_score: int = 0
    ultra_processed_score: int = 0
    
    # Top features che influenzano la predizione
    top_predictive_features: Dict[str, float] = None
    
    # Insights del cluster
    cluster_insights: Optional[ClusterInsights] = None
    
    def to_prompt_string(self) -> str:
        """Converte in stringa leggibile per il prompt"""
        parts = [
            f"🔍 USER CONTEXT (Cluster {self.predicted_cluster}, confidence: {self.cluster_confidence:.2%})",
            ""
        ]
        
        # Profilo demografico
        if self.age:
            parts.append(f"• Age: {self.age}")
        if self.diet_type and self.diet_type != 'N/A':
            parts.append(f"• Diet: {self.diet_type}")
        if self.health_conditions and self.health_conditions != 'N/A':
            parts.append(f"• Health: {self.health_conditions}")
        
        # Scores nutrizionali
        parts.append(f"• Local food score: {self.local_score}/100")
        parts.append(f"• Ultra-processed score: {self.ultra_processed_score}/100")
        
        # Top features predittive
        if self.top_predictive_features:
            parts.append("\n📊 Key dietary patterns:")
            for feat, val in list(self.top_predictive_features.items())[:3]:
                parts.append(f"  - {feat}: {val:.1f}")
        
        # Insights cluster
        if self.cluster_insights:
            parts.append(f"\n💡 Dietary profile: {self.cluster_insights.dietary_pattern}")
        
        return "\n".join(parts)
    
    def to_json(self) -> str:
        """Serializza in JSON"""
        return json.dumps(asdict(self), indent=2, ensure_ascii=False)


# ============================================
# CONTEXT ENRICHER
# ============================================

class UserContextEnricher:
    """
    Carica modelli ML e arricchisce il contesto utente
    per informare il prompt dell'agente AI
    """
    
    def __init__(
        self,
        rf_model_path: str = "rf_model.pkl",
        rf_features_path: str = "rf_features.pkl",
        kmeans_model_path: str = "kmeans_model.pkl",
        cluster_profiles_path: Optional[str] = None,
        imputer_path: Optional[str] = None,
        scaler_path: Optional[str] = None
    ):
        """
        Args:
            rf_model_path: Path al RandomForest salvato
            rf_features_path: Path alle feature names
            kmeans_model_path: Path al KMeans salvato
            cluster_profiles_path: JSON con profili cluster pre-calcolati (opzionale)
            imputer_path: Path all'imputer salvato (opzionale)
            scaler_path: Path allo scaler salvato (opzionale)
        """
        self.rf_model = joblib.load(rf_model_path)
        self.feature_names = joblib.load(rf_features_path)
        try:
            self.kmeans_model = joblib.load(kmeans_model_path)
        except:
            self.kmeans_model = None
        
        # Carica profili cluster se disponibili
        self.cluster_profiles = {}
        if cluster_profiles_path and Path(cluster_profiles_path).exists():
            # If it ends with txt then convert it to json
            if cluster_profiles_path.endswith('.txt'):
                # read the txt file and convert it to json
                with open(cluster_profiles_path, 'r') as f:
                    text = f.read()
                text = text.strip()
                text = text.replace("```json", "").replace("```", "")
                self.cluster_profiles = json.loads(text)
            else:
                with open(cluster_profiles_path, 'r') as f:
                    self.cluster_profiles = json.load(f)
        
        # Carica imputer e scaler se disponibili
        self.imputer = joblib.load(imputer_path) if imputer_path and Path(imputer_path).exists() else None
        self.scaler = joblib.load(scaler_path) if scaler_path and Path(scaler_path).exists() else None
        
        # Cache feature importance (calcolata una volta)
        self._feature_importance = None

    @classmethod
    def from_mlflow(cls, mlruns_path: str, run_id: str):
        """
        Crea un'istanza caricando gli artifact da un run di MLflow
        
        Args:
            mlruns_path: Path alla cartella mlruns
            run_id: ID del run di MLflow
        """
        # Cerca la cartella del run (MLflow usa mlruns/<exp_id>/<run_id>/artifacts)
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
            "scaler_path": os.path.join(artifacts_path, "scaler.pkl")
        }
        
        # Alcuni file potrebbero essere opzionali (es. cluster_profiles, imputer, scaler)
        # ma i principali devono esserci
        required = ["rf_model_path", "rf_features_path"]
        for req in required:
            if not os.path.exists(paths[req]):
                # Prova con nomi alternativi se necessari
                if req == "kmeans_model_path":
                    alt_path = os.path.join(artifacts_path, "clusters.pkl")
                    if os.path.exists(alt_path):
                        paths[req] = alt_path
                        continue
                raise FileNotFoundError(f"Required artifact {req} not found at {paths[req]}")
        
        return cls(**paths)
    
    def predict_cluster(self, user_features: pd.DataFrame) -> tuple[int, float]:
        """
        Predice cluster con confidenza
        
        Returns:
            (cluster_id, confidence)
        """
        # Assicura ordine features
        user_features = user_features[self.feature_names]
        
        probas = self.rf_model.predict_proba(user_features)[0]
        predicted_cluster = self.rf_model.predict(user_features)[0]
        confidence = probas[predicted_cluster]
        
        return int(predicted_cluster), float(confidence)
    
    def get_top_features(
        self,
        user_features: pd.DataFrame,
        n_top: int = 5
    ) -> Dict[str, float]:
        """
        Estrae le top N feature più rilevanti per questo utente
        usando feature importance del RF
        """
        user_features = user_features[self.feature_names]
        
        # Usa feature importance del modello
        if self._feature_importance is None:
            self._feature_importance = self.rf_model.feature_importances_
        
        # Combina con valori utente
        feature_scores = {}
        for i, feat in enumerate(self.feature_names):
            importance = self._feature_importance[i]
            value = user_features.iloc[0][feat]
            
            # Score = importance * normalized_value
            if not pd.isna(value):
                feature_scores[feat] = float(value)
        
        # Top N
        sorted_features = sorted(
            feature_scores.items(),
            key=lambda x: abs(x[1]),
            reverse=True
        )[:n_top]
        
        return dict(sorted_features)
    
    def get_cluster_insights(self, cluster_id: int) -> Optional[ClusterInsights]:
        """Recupera insights pre-calcolati del cluster"""
        if str(cluster_id) in self.cluster_profiles:
            profile = self.cluster_profiles[str(cluster_id)]
            return ClusterInsights(
                cluster_id=cluster_id,
                cluster_size=profile.get('size', 0),
                dominant_features=profile.get('dominant_features', {}),
                dietary_pattern=profile.get('pattern', 'Unknown pattern')
            )
        return None
    
    def enrich_context(
        self,
        user_data: Dict[str, Any],
        user_features: pd.DataFrame
    ) -> UserContext:
        """
        Metodo principale: genera contesto completo
        
        Args:
            user_data: Dict con dati grezzi utente (età, dieta, etc.)
            user_features: DataFrame con features numeriche per RF
        
        Returns:
            UserContext completo
        """
        # 0. Preprocessing (Imputazione e Scaling)
        processed_features = user_features.copy()
        
        # Assicura che le colonne siano presenti per l'imputer/scaler
        # Se mancano colonne richieste dal modello, verrebbero aggiunte con NaN o default?
        # Per ora assumiamo che user_features contenga le colonne necessarie
        
        if self.imputer is not None:
            # Applica imputer solo sulle feature previste
            processed_features[self.feature_names] = self.imputer.transform(processed_features[self.feature_names])
            
        if self.scaler is not None:
            # Applica scaler solo sulle feature previste
            processed_features[self.feature_names] = self.scaler.transform(processed_features[self.feature_names])

        # 1. Predizione cluster
        cluster, confidence = self.predict_cluster(processed_features)
        
        # 2. Top features (usiamo i valori processati per coerenza)
        top_features = self.get_top_features(processed_features)
        
        # Insights cluster
        insights = self.get_cluster_insights(cluster)
        
        # Costruisci contesto
        context = UserContext(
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
        
        return context


# ============================================
# INTEGRAZIONE CON RAGAgent
# ============================================

class EnrichedRAGAgent:
    """
    Versione potenziata del RAGAgent con contesto ML
    """
    
    def __init__(
        self,
        llm,
        vectorstore,
        context_enricher: UserContextEnricher,
        enable_ml_context: bool = True
    ):
        self.llm = llm
        self.vectorstore = vectorstore
        self.enricher = context_enricher
        self.enable_ml_context = enable_ml_context
    
    def answer(
        self,
        question: str,
        user_data: Optional[Dict] = None,
        user_features: Optional[pd.DataFrame] = None,
        retrieve_docs: bool = True
    ):
        """
        Risponde con RAG + contesto ML
        
        Args:
            question: Domanda dell'utente
            user_data: Dati grezzi utente (opzionale)
            user_features: Features per ML (opzionale)
            retrieve_docs: Se False, skip RAG
        """
        # 1. Recupera documenti RAG
        docs = []
        if retrieve_docs:
            from rag.retriever import retrieve_context
            docs = retrieve_context(self.vectorstore, question, k=3)
        
        # 2. Genera contesto ML
        ml_context_str = ""
        if self.enable_ml_context and user_data and user_features is not None:
            try:
                user_context = self.enricher.enrich_context(user_data, user_features)
                ml_context_str = user_context.to_prompt_string()
            except Exception as e:
                print(f"⚠️ ML context generation failed: {e}")
        
        # 3. Costruisci prompt
        if not docs and not ml_context_str:
            # Fallback: chat puro
            return self.llm.generate(
                f"User: {question}\nAssistant:",
                max_new_tokens=200
            )
        
        # Prompt arricchito
        prompt_parts = ["You are a helpful scientific assistant specialized in nutrition and health."]
        
        # Aggiungi contesto ML
        if ml_context_str:
            prompt_parts.extend([
                "",
                "=== USER PROFILE ===",
                ml_context_str,
                "",
                "Use this profile to personalize your advice. Consider the user's dietary patterns, health status, and cluster characteristics."
            ])
        
        # Aggiungi contesto RAG
        if docs:
            rag_context = "\n\n".join([f"- {d.page_content}" for d in docs])
            prompt_parts.extend([
                "",
                "=== SCIENTIFIC CONTEXT ===",
                rag_context,
                "",
                "Use this context ONLY if relevant to the question."
            ])
        
        prompt_parts.extend([
            "",
            f"User question: {question}",
            "",
            "Answer:"
        ])
        
        final_prompt = "\n".join(prompt_parts)
        
        return self.llm.generate(final_prompt, max_new_tokens=250)


# ============================================
# UTILITY: Genera profili cluster
# ============================================

def generate_cluster_profiles(
    df: pd.DataFrame,
    feature_cols: List[str],
    output_path: str = "/Users/mdecarlo/Documents/CMCC/Projects/SWITCH/switch_agent/models/cluster_profiles.json"
):
    """
    Analizza il dataset e genera profili interpretativi per ogni cluster
    Da eseguire offline dopo il training
    """
    profiles = {}
    
    for cluster_id in df['cluster'].unique():
        cluster_df = df[df['cluster'] == cluster_id]
        
        # Feature medie
        dominant = {}
        for col in feature_cols[:10]:  # top 10
            if col in cluster_df.columns:
                mean_val = cluster_df[col].mean()
                if not pd.isna(mean_val):
                    dominant[col] = round(float(mean_val), 2)
        
        # Pattern interpretativo (personalizza in base ai tuoi dati)
        pattern = f"Cluster {cluster_id} profile"
        if 'local_score' in dominant:
            if dominant['local_score'] > 60:
                pattern = "High local food consumption"
            elif dominant['local_score'] < 30:
                pattern = "Low local food preference"
        
        profiles[str(cluster_id)] = {
            'size': len(cluster_df),
            'dominant_features': dominant,
            'pattern': pattern
        }
    
    with open(output_path, 'w') as f:
        json.dump(profiles, f, indent=2)
    
    print(f"✅ Cluster profiles saved to {output_path}")
    return profiles


# ============================================
# ESEMPIO D'USO
# ============================================

if __name__ == "__main__":
    # Setup enricher
    enricher = UserContextEnricher(
        rf_model_path="/Users/mdecarlo/Documents/CMCC/Projects/SWITCH/ML/notebooks/rf_model.pkl",
        rf_features_path="/Users/mdecarlo/Documents/CMCC/Projects/SWITCH/ML/notebooks/rf_features.pkl",
        kmeans_model_path="/Users/mdecarlo/Documents/CMCC/Projects/SWITCH/ML/notebooks/kmeans_model.pkl"
    )
    
    # Esempio dati utente
    user_data = {
        'id': 'user_42',
        'age': 35,
        'diet': 'Vegetariana',
        'health_conditions': 'None',
        'local_score': 65,
        'ultra_processed_score': 25
    }
    
    # Features numeriche (esempio)
    user_features = pd.DataFrame({
        'eta': [35],
        'local_score': [65],
        'ultra_proc_score': [25],
    })
    
    # Genera contesto
    context = enricher.enrich_context(user_data, user_features)
    
    # Output per il prompt
    print("=== CONTEXT FOR PROMPT ===")
    print(context.to_prompt_string())
    
    print("\n=== JSON OUTPUT ===")
    print(context.to_json())