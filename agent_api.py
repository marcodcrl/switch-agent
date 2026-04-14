"""
agent_api.py - Enhanced con supporto profilo utente opzionale
"""

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

from llm.llm_loader import LocalLLM
# Aggiunge la root del progetto al path
import os
import sys

project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)
from rag.enhanced_agent import EnhancedRAGAgent

app = FastAPI()

# Aggiungi CORS per permettere chiamate dal sito web
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = LocalLLM(device="cpu")
import os

agent = EnhancedRAGAgent(llm, enable_ml_context=True, 
                            mlruns_path="./mlruns",
                            run_id="98c02673ce8c44a3b68ec64732a164cb")


class Query(BaseModel):
    question: str
    conversation_id: Optional[int] = None
    user_profile: Optional[Dict[str, Any]] = None


@app.post("/ask")
async def ask(request: Request):
    """
    Endpoint principale con supporto profilo opzionale. 
    Riceve il payload grezzo per massima flessibilità.
    """
    try:
        data = await request.json()
        print(f"📥 Received payload: {data}")
    except Exception as e:
        return {"error": f"Invalid JSON: {str(e)}"}, 400

    question = data.get("question") or data.get("text")
    user_profile = data.get("user_profile")
    
    if not question:
        return {"error": "Missing 'question' or 'text' field"}, 422

    print(f"👤 User Profile: {user_profile is not None}")
    
    answer = agent.run(question, user_profile=user_profile)
    
    print("🤖 Agent Answer:\n", answer[:100] + "..." if len(answer) > 100 else answer)
    
    return {
        "answer": answer,
        "ml_context_used": user_profile is not None
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "ml_enricher_available": agent.enricher is not None
    }