import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import PromptTemplate

# NEW: Translation support
from googletrans import Translator

# Load env
load_dotenv()

translator = Translator()


# 🔹 Step 1: Setup LLM
def load_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0.3,
        max_tokens=512,
        api_key=os.environ.get("GROQ_API_KEY"),
    )


# 🔹 Step 2: Load Vector DB

def load_vectorstore():
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.load_local(
        "vectorstore/db_faiss",
        embedding_model,
        allow_dangerous_deserialization=True
    )
    return db


# 🔹 Step 3: Prompt (Improved)

def get_prompt():
    template = """You are a helpful medical assistant.

Follow these rules:
1. Answer ONLY from the given context.
2. Do NOT use outside knowledge.
3. If answer is not found, say "Not available in document."
4. Keep answer short and clear.

Context:
{context}

Question:
{input}

Answer:
"""
    return PromptTemplate(template=template, input_variables=["context", "input"])


# 🔹 Step 4: Build RAG Chain

def create_rag_chain():
    llm = load_llm()
    db = load_vectorstore()
    prompt = get_prompt()

    retriever = db.as_retriever(search_kwargs={"k": 6})

    combine_docs_chain = create_stuff_documents_chain(llm, prompt)

    rag_chain = create_retrieval_chain(retriever, combine_docs_chain)

    return rag_chain

# 🔹 Step 5: Detect Language

def is_hindi(text):
    return any('\u0900' <= char <= '\u097F' for char in text)


# 🔹 Step 6: Chat Loop

def chat():
    rag_chain = create_rag_chain()

    print("\n🤖 Medical Chatbot Ready! (Hindi + English Supported)")
    print("Type 'quit' to exit\n")

    while True:
        user_query = input("🧑 You: ")

        if user_query.lower() in ["quit", "exit", "q"]:
            print("👋 Exiting chatbot...")
            break

        if not user_query.strip():
            print("⚠️ Please enter a valid question.\n")
            continue

        try:
            # 🔥 Detect Hindi
            if is_hindi(user_query):
                translated_query = translator.translate(user_query, dest='en').text
            else:
                translated_query = user_query

            # 🔥 Run RAG
            response = rag_chain.invoke({"input": translated_query})
            answer = response["answer"]

            # 🔥 Translate back to Hindi if needed
            if is_hindi(user_query):
                answer = translator.translate(answer, dest='hi').text

            print("\n🤖 Bot:", answer)

            print("\n📚 Sources:")
            for doc in response["context"]:
                print(f"- {doc.metadata} -> {doc.page_content[:150]}...")

            print("\n" + "-"*60)

        except Exception as e:
            print("❌ Error:", e)


# 🔹 Run App

if __name__ == "__main__":
    chat()