from chromadb import Client
from sentence_transformers import SentenceTransformer
import numpy as np

# --- 1. Connetti a Chroma ---
client = Client()
try:
    collection = client.get_collection("dieta_co2")
    print("Collection trovata:", collection.name)
except:
    collection = client.create_collection("dieta_co2")
    print("Collection creata:", collection.name)

# --- 2. Verifica quanti documenti ci sono ---
docs = collection.get()
num_docs = len(docs["documents"])
print("Numero documenti nella collection:", num_docs)
print("Documenti presenti:", docs["documents"])

# --- 3. Inizializza il modello di embeddings ---
model = SentenceTransformer("all-MiniLM-L6-v2")

# --- 4. Test query con KB attuale ---
query = "piatti a basso impatto ambientale e salutari"
query_emb = model.encode([query])

results = collection.query(query_embeddings=query_emb, n_results=1)
print("\nRisultato query con KB attuale:")
print(results)

# --- 5. Aggiungi un documento di test se la KB è vuota ---
if num_docs == 0:
    doc_text = "La quinoa è salutare e a basso impatto di CO2"
    doc_emb = model.encode([doc_text])
    collection.add(
        ids=["test1"],
        documents=[doc_text],
        embeddings=doc_emb,
        metadatas=[{"source": "manual"}]
    )
    print("\nDocumento di test aggiunto alla collection.")

    # Verifica subito il retrieval
    results_after = collection.query(query_embeddings=query_emb, n_results=1)
    print("\nRisultato query dopo aver aggiunto il documento di test:")
    print(results_after)
else:
    print("\nKB non vuota, salto aggiunta documento di test.")
