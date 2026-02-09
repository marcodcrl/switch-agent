from langchain_chroma import Chroma
from sentence_transformers import SentenceTransformer
from config.settings import CHROMA_DIR, COLLECTION_NAME, EMBEDDING_MODEL

class CustomEmbeddings:
    def __init__(self, model_name):
        self.model = SentenceTransformer(model_name)
    
    def embed_documents(self, texts):
        return self.model.encode(texts).tolist()
    
    def embed_query(self, text):
        return self.model.encode([text])[0].tolist()

def load_vectorstore():
    embedding_function = CustomEmbeddings(EMBEDDING_MODEL)
    return Chroma(
        persist_directory=CHROMA_DIR,
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_function
    )

def retrieve_context(vectorstore, query, k=5):
    docs = vectorstore.similarity_search(query, k=k)
    return docs