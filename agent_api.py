"""
agent_api.py - Enhanced con supporto profilo utente opzionale
"""

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Optional, Dict

from llm.llm_loader import LocalLLM
import sys
sys.path.append("/Users/mdecarlo/Documents/CMCC/Projects/SWITCH/switch_agent/rag/")
sys.path.append("/Users/sdanhash/Desktop/switch-agent/rag/")
from rag.enhanced_agent import EnhancedRAGAgent

app = FastAPI()

llm = LocalLLM(device="cpu")
import os

agent = EnhancedRAGAgent(llm, enable_ml_context=True, 
                            mlruns_path="./mlruns",
                            run_id="3d6154dfb8ee46eb972f01d09b3295a8")


class UserProfile(BaseModel):
    """Profilo utente opzionale per context enrichment"""
    age: Optional[int] = None
    diet: Optional[str] = None
    health_conditions: Optional[str] = None
    willing_to_change: Optional[str] = None
    local_score: int = 0
    ultra_processed_score: int = 0
    servings_per_week: Optional[Dict[str, float]] = Field(default_factory=dict)


class Query(BaseModel):
    text: str
    user_profile: Optional[UserProfile] = None


@app.post("/ask")
def ask(q: Query):
    """
    Endpoint principale con supporto profilo opzionale
    
    Example 1 - Senza profilo:
    {
        "text": "What foods have low CO2?"
    }
    
    Example 2 - Con profilo:
    {
        "text": "How can I reduce meat consumption?",
        "user_profile": {
            "age": 30,
            "diet": "Onnivora",
            "local_score": 45,
            "ultra_processed_score": 60,
            "servings_per_week": {
                "carne_rossa_serv_week": 5,
                "legumi_serv_week": 2
            }
        }
    }
    """
    # Converti Pydantic model a dict se presente
    profile_dict = None
    if q.user_profile:
        profile_dict = q.user_profile.dict()
    
    answer = agent.run(q.text, user_profile=profile_dict)
    
    return {
        "answer": answer,
        "ml_context_used": profile_dict is not None
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "ml_enricher_available": agent.enricher is not None
    }