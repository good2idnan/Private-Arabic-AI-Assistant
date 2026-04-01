# 🤖 Private Arabic AI Assistant

![Private Arabic AI Assistant](assets/hero.png)

A secure, 100% offline Retrieval-Augmented Generation (RAG) assistant designed for private document analysis in both **Arabic** and **English**. 

This application uses the latest local LLMs and advanced retrieval techniques to ensure your data never leaves your machine.

---

## ✨ Key Features
- **🌍 Bilingual Intelligence:** Seamlessly switch between Arabic and English queries.
- **🔒 Privacy First:** Powered by **Ollama**, ensuring all data stays local.
- **🔍 Advanced Retrieval:** Uses **Hybrid Search** (Vector + BM25) and **BGE-M3 Re-ranking** for industry-leading accuracy.
- **💻 Modern Streamlit UI:** A clean, interactive chat interface with document upload capabilities.
- **🧱 Modular Engine:** Easy to extend or swap models (Llama 3.3, Mistral, etc.).

---

## 🏗️ Technical Architecture

The assistant follows a **production-grade RAG flow**:

```mermaid
graph LR
    User[👤 User] --> UI[Streamlit UI]
    UI --> Engine[RAG Engine]
    
    subgraph "Knowledge Retrieval"
    Engine --> Hybrid[Hybrid Search: Vector + BM25]
    Hybrid --> Reranker[BGE-M3 Cross-Encoder]
    Reranker --> Context[Filtered Context]
    end
    
    Context --> LLM[Local Llama 3.3]
    LLM --> Response[💬 Answer]
```

---

## 🚀 Quick Start

### 1. Prerequisites
- **Ollama:** Install from [ollama.com](https://ollama.com/).
- **Models:** Download the required models:
  ```bash
  ollama pull llama3.3
  ollama pull nomic-embed-text
  ```

### 2. Manual Setup
```bash
# Clone the repository
git clone <your-repo-link>
cd Private-Arabic-AI-Assistant

# Install dependencies
pip install -r requirements.txt

# Run the app
streamlit run app.py
```

### 3. Docker Setup (Recommended)
```bash
docker-compose up -d
```
Access the app at `http://localhost:8501`.

---

## 📖 How It Works
1. **Ingestion:** When you upload documents, the engine uses **Semantic Chunking** to break down text based on meaning, not just length.
2. **Hybrid Search:** It searches for answers using both conceptual meaning (Vector) and exact keyword matching (BM25).
3. **Re-ranking:** It uses a secondary "Teacher" model (BGE-M3) to grade the top 10 results and pick the 3 most relevant ones for the final answer.
4. **Contextual Memory:** The AI remembers your previous questions to provide coherent follow-up answers.

---

## 🚧 Roadmap
- [ ] Add support for Excel and PowerPoint files (.xlsx, .pptx).
- [ ] Integrate **Vision support** for analyzing images inside PDFs.
- [ ] Implement user authentication for team usage.

---

*Built with ❤️ by [Muhammad Idnan](https://github.com/good2idnan/)*
