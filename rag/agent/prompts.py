from llm.prompt_templates import RAG_PROMPT

class PromptBuilder:
    """
    Classe per la costruzione dinamica dei prompt dell'agente.
    """
    
    @staticmethod
    def build_pure_rag_prompt(question: str, context_docs: list) -> str:
        """Costruisce il prompt per la modalità RAG pura (senza profilo)."""
        if not context_docs:
            return f"User: {question}\nAssistant:"
            
        context_str = "\n\n".join([f"- {d.page_content}" for d in context_docs])
        return RAG_PROMPT.format(context=context_str, question=question)

    @staticmethod
    def build_enriched_prompt(question: str, ml_context_str: str, context_docs: list) -> str:
        """Costruisce il prompt arricchito con contesto ML e RAG."""
        if not context_docs:
            # Chat con solo ML context
            return f"""You are a helpful nutrition assistant. your task is to answer the user's question, and provide helpful advice customised for the user.
The user has the following profile:
{ml_context_str}

Use this profile to personalize your advice.
Keep your answer concise and helpful.
Do not make up a whole conversation, just answer the user's question.

User: {question}
Assistant: 
<|startdesc|>
"""
        
        # RAG + ML context
        rag_context = "\n\n".join([f"- {d.page_content}" for d in context_docs])
        return f"""You are a scientific assistant specialized in nutrition.

{ml_context_str}

Scientific context (use ONLY if relevant):
{rag_context}

User question: {question}

Answer (personalized based on user profile):
<|startdesc|>"""

    @staticmethod
    def build_enriched_messages(question: str, ml_context_str: str, context_docs: list) -> str:
        if not context_docs:
            return [
                {"role": "system", "content": 
f"""You are a helpful nutrition assistant. your task is to answer the user's question, and provide helpful advice customised for the user.
The user has the following profile:
{ml_context_str}

Use this profile to personalize your advice.
Keep your answer concise and helpful.
Do not make up a whole conversation, just answer the user's question."""
                },
                {"role": "user", "content": question}
            ]
        else:
            rag_context = "\n\n".join([f"- {d.page_content}" for d in context_docs])
            return [
                {"role": "system", "content": 
                f"""You are a scientific assistant specialized in nutrition.

{ml_context_str}

Scientific context (use ONLY if relevant):
{rag_context}

User question: {question}

Answer (personalized based on user profile):
<|startdesc|>"""},
                {"role": "user", "content": question}
            ]
            