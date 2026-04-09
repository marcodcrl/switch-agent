"""
Enhanced RAG Agent con user profile enrichment
Versione aggiornata con supporto per profilo opzionale
"""

from llm.prompt_templates import RAG_PROMPT
from rag.retriever import load_vectorstore, retrieve_context
from typing import Optional, Dict, Any
import pandas as pd


class EnhancedRAGAgent:
    """
    RAG Agent potenziato con contesto utente opzionale
    """
    
    def __init__(
        self, 
        llm, 
        enable_ml_context: bool = True,
        mlruns_path: Optional[str] = None,
        run_id: Optional[str] = None
    ):
        self.llm = llm
        self.vectorstore = load_vectorstore()
        self.enable_ml_context = enable_ml_context
        
        # Carica ML enricher solo se abilitato
        self.enricher = None
        if enable_ml_context:
            try:
                from rag.user_context_enricher import UserContextEnricher
                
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

    def run(self, question: str, user_profile: Optional[Dict] = None):
        """Entry point standard per CLI / API / Django"""
        return self.answer(question, user_profile)

    def answer(self, question: str, user_profile: Optional[Dict] = None):
        """
        Genera risposta con RAG + opzionale contesto ML
        
        Args:
            question: Domanda dell'utente
            user_profile: Dict opzionale con profilo utente
                {
                    'age': 30,
                    'diet': 'Onnivora',
                    'local_score': 50,
                    'ultra_processed_score': 40,
                    'servings_per_week': {...},
                    'health_conditions': None,
                    'willing_to_change': None
                }
        """
        # Recupera documenti RAG
        docs = retrieve_context(self.vectorstore, question, k=3)

        # --- MODALITÀ 1: No profile → RAG puro ---
        if not user_profile or not self.enable_ml_context:
            if not docs:
                # Chat mode semplice
                return self.llm.generate(
                    f"User: {question}\nAssistant:",
                    max_new_tokens=200
                )
            
            # RAG mode standard
            context = "\n\n".join([f"- {d.page_content}" for d in docs])
            prompt = RAG_PROMPT.format(context=context, question=question)
            return self.llm.generate(prompt, max_new_tokens=200)

        # --- MODALITÀ 2: Con profile → RAG + ML context ---
        try:
            # Genera ML context
            ml_context_str = self._generate_ml_context(user_profile)
            
            # Costruisci prompt arricchito
            if not docs:
                # Chat con solo ML context
                prompt = f"""You are a helpful nutrition assistant.

{ml_context_str}

Use this profile to personalize your advice.

User question: {question}

Answer:
<|startdesc|>"""
            else:
                # RAG + ML context
                rag_context = "\n\n".join([f"- {d.page_content}" for d in docs])
                prompt = f"""You are a scientific assistant specialized in nutrition, obesity, type 2 diabetes, and sustainable diets.

{ml_context_str}

Scientific context (use ONLY if relevant):
{rag_context}

User question: {question}

Answer (personalized based on user profile):
<|startdesc|>"""
            
            return self.llm.generate(prompt, max_new_tokens=250)
            
        except Exception as e:
            print(f"⚠️ ML context generation failed: {e}")
            # Fallback a RAG standard
            if docs:
                context = "\n\n".join([f"- {d.page_content}" for d in docs])
                prompt = RAG_PROMPT.format(context=context, question=question)
                return self.llm.generate(prompt, max_new_tokens=200)
            return self.llm.generate(f"User: {question}\nAssistant:", max_new_tokens=200)

    def _generate_ml_context(self, user_profile: Dict) -> str:
        """
        Genera stringa di contesto ML da user_profile
        """
        if not self.enricher:
            return ""
        
        # Costruisci DataFrame features per RF
        features_dict = {
            'eta': user_profile.get('age', 0),
            'local_score': user_profile.get('local_score', 0),
            'ultra_proc_score': user_profile.get('ultra_processed_score', 0),
        }
        
        # Aggiungi servings
        if 'servings_per_week' in user_profile:
            features_dict.update(user_profile['servings_per_week'])
        
        user_features = pd.DataFrame([features_dict])
        
        # Genera UserContext
        user_data = {
            'id': 'current_user',
            'age': user_profile.get('age'),
            'diet': user_profile.get('diet'),
            'health_conditions': user_profile.get('health_conditions'),
            'willing_to_change': user_profile.get('willing_to_change'),
            'local_score': user_profile.get('local_score', 0),
            'ultra_processed_score': user_profile.get('ultra_processed_score', 0)
        }
        
        context = self.enricher.enrich_context(user_data, user_features)
        return context.to_prompt_string()