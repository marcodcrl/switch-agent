from typing import Optional, Dict, Any
from rag.retriever import load_vectorstore, retrieve_context
from rag.agent.ml_interface import MLInterface
from rag.agent.prompts import PromptBuilder

class EnhancedRAGAgent:
    """
    RAG Agent potenziato con contesto utente opzionale, 
    rifattorizzato per una migliore organizzazione.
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
        
        # Gestione interfaccia ML
        self.ml_interface = MLInterface(
            enable_ml_context=enable_ml_context,
            mlruns_path=mlruns_path,
            run_id=run_id
        )

    @property
    def enricher(self):
        """Espone l'enricher per compatibilità all'indietro."""
        return self.ml_interface.enricher

    @property
    def enable_ml_context(self):
        """Espone il flag per compatibilità all'indietro."""
        return self.ml_interface.enable_ml_context

    def run(self, question: str, user_profile: Optional[Dict] = None):
        """Entry point standard per CLI / API / Django"""
        return self.answer(question, user_profile)

    def answer(self, question: str, user_profile: Optional[Dict] = None):
        """
        Genera risposta con RAG + opzionale contesto ML
        """
        # 1. Recupera documenti RAG
        docs = retrieve_context(self.vectorstore, question, k=3)

        # 2. Determina modalità d'uso
        has_profile = user_profile and self.enable_ml_context
        
        if not has_profile:
            # --- MODALITÀ 1: No profile → RAG puro ---
            prompt = PromptBuilder.build_pure_rag_prompt(question, docs)
            print("final prompt option 1: ", prompt)
            return self.llm.generate(prompt=prompt, max_new_tokens=700)

        # --- MODALITÀ 2: Con profile → RAG + ML context ---
        try:
            # Genera ML context tramite l'interfaccia dedicata
            ml_context_str = self.ml_interface.generate_context_string(user_profile)
            
            # Costruisci prompt arricchito
            messages = PromptBuilder.build_enriched_messages(question, ml_context_str, docs)
            
            print("final prompt option 2: ", messages)
            return self.llm.generate(messages=messages, max_new_tokens=700)
            
        except Exception as e:
            print(f"⚠️ Agent error during enriched generation: {e}")
            # Fallback a RAG standard
            prompt = PromptBuilder.build_pure_rag_prompt(question, docs)
            return self.llm.generate(prompt, max_new_tokens=700)
