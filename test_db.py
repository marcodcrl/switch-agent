import os
from langchain_core.documents import Document
from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer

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

# ---------------- Test ChromaDB ----------------
persist_dir = "chroma_db_test"  # Usa lo stesso path dell'agente!

print("🔍 VERIFICA CHROMADB")
print(f"Directory: {persist_dir}")
print(f"Esiste? {os.path.exists(persist_dir)}")

# Carica il vectorstore
vectorstore = Chroma(
    collection_name="dieta_co2",
    persist_directory=persist_dir,
    embedding_function=embedding_model
)

# 1. Verifica numero documenti
print("\n📊 STATISTICHE COLLECTION")
collection = vectorstore._collection
count = collection.count()
print(f"Numero documenti: {count}")

# 2. Ottieni tutti i documenti
if count > 0:
    all_docs = collection.get(include=["documents", "metadatas"])
    print(f"\n📄 DOCUMENTI PRESENTI ({len(all_docs['documents'])}):")
    for i, (doc, meta) in enumerate(zip(all_docs['documents'], all_docs['metadatas'])):
        print(f"\n{i+1}. {doc[:100]}...")
        print(f"   Metadata: {meta}")

# 3. Test ricerca similarity
print("\n🔍 TEST RICERCA")
queries = ["proteine", "CO2", "alimenti", "quinoa"]
for query in queries:
    results = vectorstore.similarity_search(query, k=2)
    print(f"\nQuery: '{query}' -> {len(results)} risultati")
    for i, r in enumerate(results):
        print(f"  {i+1}. {r.page_content[:80]}...")

# 4. Test con score
print("\n📈 TEST CON SIMILARITY SCORE")
results_with_score = vectorstore.similarity_search_with_score("CO2", k=2)
for doc, score in results_with_score:
    print(f"Score: {score:.4f} - {doc.page_content[:80]}...")