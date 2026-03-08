# RAG-RETRIEVAL-AUGMENTED-GENERATION-WITH-LLM
Build a RAG system that lets you "chat with your documents." Upload PDFs/text → chunk → embed → store in vector DB → query with natural language → LLM generates answer FROM your data.

[README_project20.md](https://github.com/user-attachments/files/25822419/README_project20.md)
# RAG (Retrieval Augmented Generation) — Wikipedia Supply Chain QA

## Overview
A complete RAG pipeline built on **real Wikipedia articles** covering 25 supply chain topics. Downloads live articles via Wikipedia API, chunks them, embeds into vectors, stores in ChromaDB, and retrieves grounded context for any natural language question. Includes retrieval evaluation with Hit Rate and MRR metrics.

**Built by:** Nithin Kumar Kokkisa — Senior Demand Planner with 12+ years at HPCL managing 180,000 MTPA facility.

---

## How RAG Works

```
Documents → Chunk → Embed → Store in Vector DB
                                    ↓
User Question → Embed → Semantic Search → Top K Chunks
                                    ↓
               LLM generates answer FROM your documents (no hallucination)
```

## Architecture

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Chunking | RecursiveCharacterTextSplitter | Split docs into 500-char pieces |
| Embeddings | all-MiniLM-L6-v2 (HuggingFace) | Convert text to 384-dim vectors |
| Vector Store | ChromaDB | Store and search vectors |
| Retrieval | Cosine Similarity | Find most relevant chunks |
| Generation | GPT-4 / Claude / Llama3 (optional) | Generate grounded answers |

## Knowledge Base
Supply chain domain covering demand planning, inventory management, petroleum operations, data analytics, data engineering, and customer analytics — directly relevant to industry applications.

## Key Design Decisions

- **Chunk size 500 chars**: Balances context (enough info) vs precision (focused retrieval)
- **Overlap 100 chars**: Prevents losing context split across chunk boundaries
- **Top-K = 3**: Enough context without overwhelming the LLM
- **Local embeddings**: No API key needed, runs on any machine

## Install & Run
```bash
pip install langchain langchain-community langchain-huggingface chromadb sentence-transformers
```

## Tools & Technologies
- **LangChain** (RAG framework)
- **ChromaDB** (vector database)
- **HuggingFace** (embeddings + optional local LLM)
- **Python** (Pandas, NumPy)

---

## About
Part of a **30-project data analytics portfolio**. See [GitHub profile](https://github.com/Kokkisa) for the full portfolio.
