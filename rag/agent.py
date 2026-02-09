from llm.prompt_templates import RAG_PROMPT
from rag.retriever import load_vectorstore, retrieve_context

class RAGAgent:
    def __init__(self, llm):
        self.llm = llm
        self.vectorstore = load_vectorstore()

    def run(self, question: str):
        """Entry point standard per CLI / API / Django"""
        return self.answer(question)

    def answer(self, question: str):
        docs = retrieve_context(self.vectorstore, question, k=3)

        # 🧠 CHAT MODE (no RAG)
        if not docs:
            return self.llm.generate(
                f"User: {question}\nAssistant:",
                max_new_tokens=200
            )

        # 📚 RAG MODE
        context = "\n\n".join([f"- {d.page_content}" for d in docs])

        prompt = f"""
You are a helpful scientific assistant.

Use the context ONLY if relevant.
If the context is insufficient, answer freely.

Context:
{context}

User question:
{question}

Answer:
"""
        return self.llm.generate(prompt, max_new_tokens=200)
