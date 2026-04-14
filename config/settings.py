import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db_test")
COLLECTION_NAME = "dieta_co2"  # 👈 CAMBIATO!

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"  # 👈 FULL PATH!

LLM_MODEL_NAME = "gpt2"
DEVICE = "cpu"