# 🩺 AI Medical Chatbot (RAG Based)

This project is an AI-powered Medical Chatbot that answers user queries from medical PDF documents using **Retrieval-Augmented Generation (RAG)**.

---

 🚀 Features

-  PDF-based Question Answering  
-  RAG (Retrieval-Augmented Generation)  
-  FAISS Vector Database  
-  Groq LLM (LLaMA 3)  
-  Chatbot UI (Streamlit)  
-  Hindi + English Support  
-  Source Document Display  

---

 🏗️ Project Architecture

1. Load PDF documents  
2. Split text into chunks  
3. Convert text into embeddings  
4. Store embeddings in FAISS  
5. Retrieve relevant chunks based on query  
6. Generate answer using LLM  

---

Technologies Used

- Python  
- LangChain  
- FAISS  
- HuggingFace Embeddings  
- Groq API  
- Streamlit  

---

How to Run

1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/medical-chatbot-rag.git
cd medical-chatbot-rag
