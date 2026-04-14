import os

os.environ["TORCHVISION_SKIP_IMAGES"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
torch.set_num_threads(1)

# Aggiunge la root del progetto al path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.append(project_root)

from llm.llm_loader import LocalLLM
from rag.agent import RAGAgent

print("Agent ready. Type 'exit' or 'quit' to close.")

# MODEL_PATH = "/Users/mdecarlo/Documents/CMCC/Projects/SWITCH/ML/fine_tuned_gpt2_70"
# MODEL_PATH = "/Users/mdecarlo/Documents/CMCC/Projects/SWITCH/switch_agent/transformers/src/transformers/models/phy3"
llm = LocalLLM(device="cpu")
# llm = LocalLLM(model_name="microsoft/Phi-3-mini-4k-instruct", device="cpu")
agent = RAGAgent(llm)

# Verifica DB all'avvio
try:
    count = agent.vectorstore._collection.count()
    print(f"📊 Documenti nel DB: {count}")
except Exception as e:
    print(f"⚠️ Errore verifica DB: {e}")

if __name__ == "__main__":
    print("Agent ready. Type 'exit' or 'quit' to close.")
    while True:
        try:
            q = input(">>> ")
            if q.lower() in ["exit", "quit"]:
                print("Exiting...")
                break

            answer = agent.answer(q)
            print("\n--- ANSWER ---")
            print(answer)
            print("\n----------------\n")

        except KeyboardInterrupt:
            print("\nExiting...")
            break
        except Exception as e:
            print(f"Error: {e}")
            break