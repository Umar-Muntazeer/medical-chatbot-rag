import streamlit as st   # ✅ FIRST STREAMLIT IMPORT

# ✅ MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Medical Chatbot",
    page_icon="🩺",
    layout="wide"
)

import os
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain

load_dotenv()


# 🎨 PREMIUM + MOBILE CSS

st.markdown("""
<style>

/* Background */
body {
    background: linear-gradient(to right, #eef2f3, #ffffff);
}

/* Chat bubbles */
.user-msg {
    background-color: #DCF8C6;
    padding: 10px 15px;
    border-radius: 12px;
    margin: 5px 0;
    text-align: right;
    max-width: 80%;
    margin-left: auto;
}

.bot-msg {
    background-color: #F1F0F0;
    padding: 10px 15px;
    border-radius: 12px;
    margin: 5px 0;
    text-align: left;
    max-width: 80%;
}

/* Header */
.main-title {
    font-size: 32px;
    font-weight: bold;
    text-align: center;
    color: #2c3e50;
    margin-bottom: 10px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #f7f9fb;
}

/* Mobile Responsive */
@media (max-width: 768px) {
    .main-title {
        font-size: 22px !important;
    }
    .user-msg, .bot-msg {
        font-size: 14px !important;
        padding: 8px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# UI HEADER

st.markdown('<div class="main-title">🩺 Medical Ai Chatboat</div>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("📘 About")
st.sidebar.write("AI Medical Chatbot using RAG + FAISS + Groq")

if st.sidebar.button("🧹 Clear Chat"):
    st.session_state.messages = []
    st.rerun()


# Vector DB

DB_FAISS_PATH = "vectorstore/db_faiss"

@st.cache_resource
def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)


# LLM

def load_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        api_key=os.environ.get("GROQ_API_KEY"),
    )


# Prompt

def get_prompt():
    template = """You are a helpful medical assistant.

Answer ONLY from the given context.
If not found, say: Not available in document.

Context:
{context}

Question:
{input}

Answer:
"""
    return PromptTemplate(template=template, input_variables=["context", "input"])


# Chain

@st.cache_resource
def get_chain():
    db = get_vectorstore()
    llm = load_llm()
    prompt = get_prompt()

    retriever = db.as_retriever(search_kwargs={"k": 6})

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retriever, combine_docs_chain), db

# Chat Memory

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display Messages

for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f'<div class="user-msg">🧑 {msg["content"]}</div>', unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="bot-msg">🤖 {msg["content"]}</div>', unsafe_allow_html=True)


# Input

user_query = st.chat_input("Ask a medical question...")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})

    rag_chain, db = get_chain()

    with st.spinner("🤖 Thinking..."):
        response = rag_chain.invoke({"input": user_query})
        answer = response["answer"]

    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()


# Show Sources

if st.session_state.messages:
    last_msg = st.session_state.messages[-1]

    if last_msg["role"] == "assistant":
        rag_chain, db = get_chain()
        docs = db.similarity_search(last_msg["content"], k=3)

        with st.expander("📚 Source Documents"):
            for d in docs:
                st.markdown(f"**📄 Source:** {d.metadata}")
                st.write(d.page_content[:200] + "...")