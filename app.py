import streamlit as st
import sys
import os

# Aggiunge la root del progetto al path per permettere gli import
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)
from llm.llm_loader import LocalLLM
from rag.agent import RAGAgent

# Configurazione pagina
st.set_page_config(
    page_title="RAG Agent Chat",
    page_icon="🤖",
    layout="centered"
)

# Titolo
st.title("🤖 RAG Agent Chat")
st.markdown("Chatta con l'agente AI basato su RAG")

# Inizializza l'agente (cache per non ricaricare ogni volta)
@st.cache_resource
def load_agent():
    with st.spinner("🚀 Caricamento modello AI..."):
        llm = LocalLLM(device="cpu")
        agent = RAGAgent(llm)
    return agent

agent = load_agent()
st.success("✅ Agente pronto!")

# Inizializza chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Mostra cronologia messaggi
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Input utente
if prompt := st.chat_input("Fai una domanda..."):
    # Aggiungi messaggio utente
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Genera risposta
    with st.chat_message("assistant"):
        with st.spinner("🤔 Sto pensando..."):
            response = agent.answer(prompt)
        st.markdown(response)
    
    # Aggiungi risposta alla cronologia
    st.session_state.messages.append({"role": "assistant", "content": response})

# Sidebar con info
with st.sidebar:
    st.header("ℹ️ Info")
    st.write(f"**Messaggi nella chat:** {len(st.session_state.messages)}")
    
    if st.button("🗑️ Cancella cronologia"):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    st.markdown("""
    ### Come funziona
    1. Scrivi una domanda
    2. L'agente cerca nei documenti
    3. Genera una risposta basata sul contesto
    
    ### Tecnologie
    - 🧠 TinyLlama 1.1B
    - 📚 ChromaDB
    - 🔍 RAG (Retrieval Augmented Generation)
    """)