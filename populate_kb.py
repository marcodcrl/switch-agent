import os
from langchain_core.documents import Document
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer

# 🔒 Evita problemi di threading su Mac
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# ---------------- Custom Embeddings ----------------
class CustomEmbeddings:
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()
    
    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

embedding_model = CustomEmbeddings("sentence-transformers/all-MiniLM-L6-v2")

# ---------------- Chroma DB ----------------
persist_dir = "chroma_db_test"
vectorstore = Chroma(
    collection_name="dieta_co2",
    persist_directory=persist_dir,
    embedding_function=embedding_model
)

# ---------------- Documento di test ----------------
doc = Document(
    page_content="La quinoa è una fonte proteica a basso impatto di CO2 e salutare",
    metadata={"source": "manual_test"}
)

# Aggiungi documento
vectorstore.add_documents([doc])
print("✅ Documento aggiunto alla collection!")

# Verifica con ricerca
results = vectorstore.similarity_search("proteine", k=1)
print("\n🔍 Test ricerca:")
print("Query: 'proteine'")
print(f"Risultato: {results[0].page_content if results else 'Nessuno'}")