# 🧠 Mini-RAG-Terminal

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-Enabled-green.svg)
![FAISS](https://img.shields.io/badge/VectorStore-FAISS-orange.svg)

A lightweight, terminal-based Retrieval-Augmented Generation (RAG) system built for agile development and rapid testing. 

This MVP (Minimum Viable Product) is designed to explore the core mechanics of LLM orchestration, local document chunking, and vector retrieval without the overhead of heavy enterprise frameworks.

## Core Features
- **Local PDF Processing:** Efficiently parses and chunks local PDF documents using LangChain.
- **In-Memory Vector Store:** Utilizes `FAISS` and `HuggingFace Embeddings` for fast, cost-free local semantic search.
- **Terminal Multi-turn QA:** A seamless command-line interface powered by LLM (OpenAI-compatible APIs, e.g., DeepSeek) with contextual memory.
- **Hot Reloading:** Rebuild the vector index on the fly without restarting the application.

## Demo
> **[TODO: Add a GIF or screenshot of your terminal running the QA loop here]**
> *(Tip: Show a query where the LLM successfully retrieves information from your sample.pdf)*

##  Tech Stack
* **Orchestration:** LangChain
* **Embeddings:** HuggingFace (`sentence-transformers/all-MiniLM-L6-v2`)
* **Vector Database:** FAISS (Facebook AI Similarity Search)
* **LLM Provider:** DeepSeek API (OpenAI Interface Compatible)

---

## Quick Start

1) Install dependencies

```bash
pip install -r requirements.txt
```

2) Configure env

```bash
cp .env.example .env
```

Edit `.env` and set `OPENAI_API_KEY`.

3) Run

```bash
python3 mini_rag.py
```
