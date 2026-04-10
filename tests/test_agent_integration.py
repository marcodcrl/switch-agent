import sys
import os

# Aggiungi il root del progetto al path
sys.path.append(os.getcwd())

from unittest.mock import MagicMock
import sys

# Mock rag.retriever before importing EnhancedRAGAgent
mock_retriever = MagicMock()
sys.modules['rag.retriever'] = mock_retriever
mock_retriever.load_vectorstore.return_value = MagicMock()
mock_retriever.retrieve_context.return_value = []

from rag.enhanced_agent import EnhancedRAGAgent

class MockLLM:
    def generate(self, prompt, **kwargs):
        return f"Mocked response for prompt containing: {prompt[:50]}..."

def test_agent_integration():
    print("🚀 Testing EnhancedRAGAgent Integration with User Profile Mapping...")
    
    # Inizializza agente (usiamo MockLLM per non caricare il modello reale)
    llm = MockLLM()
    
    # Path degli artifact
    run_id = "3d6154dfb8ee46eb972f01d09b3295a8"
    mlruns_path = os.path.join(os.getcwd(), "mlruns")
    
    agent = EnhancedRAGAgent(llm, enable_ml_context=True, mlruns_path=mlruns_path, run_id=run_id)
    
    # Profilo utente in formato API (semplificato)
    user_profile = {
        "age": "25-34",
        "diet": "Vegan",
        "local_score": 80,
        "ultra_processed_score": 10,
        "servings_per_week": {
            "How often do you eat legumes?": "Almost every day"
        }
    }
    
    question = "Recommend some sustainable protein sources."
    
    print("\nRunning agent.answer with simplified profile...")
    try:
        response = agent.answer(question, user_profile=user_profile)
        print("\n✅ Agent response generated successfully!")
        print(f"Response snippet: {response}")
    except Exception as e:
        print(f"\n❌ Agent failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_agent_integration()
