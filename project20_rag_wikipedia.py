#!/usr/bin/env python
# coding: utf-8

# =============================================================================
# PROJECT 20: RAG (RETRIEVAL AUGMENTED GENERATION) — WIKIPEDIA SUPPLY CHAIN
# (Plan #26 — Block G: Data Engineering & Advanced)
# =============================================================================
# Author: Nithin Kumar Kokkisa
# Purpose: Build a RAG system using REAL Wikipedia articles on supply chain
#          topics. Download actual articles → chunk → embed → vector DB →
#          query with natural language → retrieve grounded answers.
#
# DATASET: Live Wikipedia articles (downloaded via API, no login needed)
#
# INSTALL: pip install langchain langchain-community langchain-huggingface
#          chromadb sentence-transformers wikipedia-api tiktoken
# =============================================================================


# =============================================================================
# PHASE 1: SETUP (5 minutes)
# =============================================================================

# !pip install langchain langchain-community langchain-huggingface chromadb sentence-transformers wikipedia-api tiktoken -q

import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.docstore.document import Document

print("All libraries loaded!")
print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


# =============================================================================
# PHASE 2: DOWNLOAD REAL WIKIPEDIA ARTICLES (10 minutes)
# =============================================================================

print("\n" + "=" * 70)
print("PHASE 2: DOWNLOADING WIKIPEDIA ARTICLES")
print("=" * 70)

import wikipediaapi

# Create Wikipedia API client
wiki = wikipediaapi.Wikipedia(
    user_agent='SupplyChainRAG/1.0 (nithinkokkisa10@gmail.com)',
    language='en'
)

# Supply chain related topics to download
topics = [
    "Supply chain management",
    "Demand forecasting",
    "Inventory management",
    "Economic order quantity",
    "Safety stock",
    "Sales and operations planning",
    "Bullwhip effect",
    "Just-in-time manufacturing",
    "Lean manufacturing",
    "Six Sigma",
    "Total quality management",
    "Enterprise resource planning",
    "Material requirements planning",
    "Warehouse management system",
    "Logistics",
    "Procurement",
    "Vendor-managed inventory",
    "Cross-docking",
    "Supply chain risk management",
    "Petroleum industry",
    "Oil refinery",
    "Liquefied petroleum gas",
    "Apache Spark",
    "Extract, transform, load",
    "Data warehouse",
]

# Download articles
documents = []
failed = []

for topic in topics:
    page = wiki.page(topic)
    if page.exists():
        content = page.text
        if len(content) > 500:  # Skip stub articles
            documents.append(Document(
                page_content=content,
                metadata={
                    "source": f"wikipedia_{topic.replace(' ', '_').lower()}",
                    "title": page.title,
                    "url": page.fullurl,
                    "topic": topic,
                    "char_count": len(content)
                }
            ))
            print(f"  Downloaded: {page.title} ({len(content):,} chars)")
        else:
            failed.append(topic)
            print(f"  Skipped (too short): {topic}")
    else:
        failed.append(topic)
        print(f"  Not found: {topic}")

print(f"\nDownload summary:")
print(f"  Successfully downloaded: {len(documents)} articles")
print(f"  Failed/skipped: {len(failed)}")
total_chars = sum(len(d.page_content) for d in documents)
print(f"  Total content: {total_chars:,} characters ({total_chars/1000:.0f} KB)")

# Show article sizes
print(f"\nArticle sizes:")
for doc in sorted(documents, key=lambda d: len(d.page_content), reverse=True)[:10]:
    print(f"  {doc.metadata['title']:40s} {len(doc.page_content):>8,} chars")


# =============================================================================
# PHASE 3: CHUNK DOCUMENTS (10 minutes)
# =============================================================================

print("\n" + "=" * 70)
print("PHASE 3: CHUNKING DOCUMENTS")
print("=" * 70)

print("""
CHUNKING STRATEGY:
  chunk_size = 800 characters (larger than typical 500 because Wikipedia
    articles have longer paragraphs with more context)
  chunk_overlap = 150 characters (ensures sentences split across chunk
    boundaries still appear complete in at least one chunk)
  
  RecursiveCharacterTextSplitter tries to split at:
    1. Paragraph breaks (\\n\\n) — preserves paragraph meaning
    2. Newlines (\\n) — preserves sentence groups
    3. Sentences (. ) — preserves individual sentences
    4. Words ( ) — last resort
    5. Characters — absolute last resort
""")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=150,
    length_function=len,
    separators=["\n\n", "\n", ". ", " ", ""]
)

# Split all documents
chunks = text_splitter.split_documents(documents)

print(f"Original articles: {len(documents)}")
print(f"After chunking: {len(chunks)} chunks")
print(f"Average chunk size: {sum(len(c.page_content) for c in chunks) / len(chunks):.0f} chars")
print(f"Min chunk size: {min(len(c.page_content) for c in chunks)} chars")
print(f"Max chunk size: {max(len(c.page_content) for c in chunks)} chars")

# Chunks per article
from collections import Counter
chunks_per_article = Counter(c.metadata['title'] for c in chunks)
print(f"\nChunks per article (top 10):")
for title, count in chunks_per_article.most_common(10):
    print(f"  {title:40s} {count:>4} chunks")

print(f"\nSample chunk:")
print(f"  Source: {chunks[0].metadata['title']}")
print(f"  Content: {chunks[0].page_content[:300]}...")


# =============================================================================
# PHASE 4: CREATE EMBEDDINGS & VECTOR STORE (10 minutes)
# =============================================================================

print("\n" + "=" * 70)
print("PHASE 4: EMBEDDINGS & VECTOR STORE")
print("=" * 70)

print("""
EMBEDDING MODEL: all-MiniLM-L6-v2
  - Converts text into 384-dimensional vectors
  - Runs LOCALLY (no API key needed)
  - Fast and good quality for semantic search
  - Free and open-source (HuggingFace)

VECTOR STORE: ChromaDB
  - In-memory vector database
  - Stores all chunk embeddings
  - Supports cosine similarity search
  - Open-source, easy to set up
""")

# Create embeddings model
print("Loading embedding model...")
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device': 'cpu'}
)

# Test embedding
test_text = "What is supply chain management?"
test_vector = embeddings.embed_query(test_text)
print(f"\nEmbedding test:")
print(f"  Text: '{test_text}'")
print(f"  Vector dimension: {len(test_vector)}")
print(f"  First 5 values: [{', '.join(f'{v:.4f}' for v in test_vector[:5])}]")

# Create vector store
print(f"\nCreating vector store from {len(chunks)} chunks...")
start = time.time()

vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="supply_chain_wiki"
)

elapsed = time.time() - start
print(f"Vector store created in {elapsed:.1f} seconds")
print(f"Total vectors stored: {len(chunks)}")


# =============================================================================
# PHASE 5: SEMANTIC SEARCH (15 minutes)
# =============================================================================

print("\n" + "=" * 70)
print("PHASE 5: SEMANTIC SEARCH — Finding Relevant Content")
print("=" * 70)

# Create retriever
retriever = vectorstore.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 4}  # return top 4 chunks
)

# Comprehensive test queries
test_queries = [
    "What is the bullwhip effect in supply chain?",
    "How does the Economic Order Quantity formula work?",
    "What is Just-in-Time manufacturing?",
    "Explain Six Sigma methodology",
    "What is safety stock and how do you calculate it?",
    "How does an oil refinery process crude oil?",
    "What is LPG and how is it stored?",
    "Explain the ETL process in data engineering",
    "What is Apache Spark used for?",
    "How does procurement work in supply chain?",
    "What is lean manufacturing?",
    "Explain Sales and Operations Planning",
]

print(f"Running {len(test_queries)} semantic search queries...\n")

for query in test_queries:
    results = retriever.invoke(query)
    sources = [d.metadata['title'] for d in results]
    
    print(f"Q: {query}")
    print(f"   Sources: {sources}")
    print(f"   Top match ({len(results[0].page_content)} chars): {results[0].page_content[:150].strip()}...")
    print()


# =============================================================================
# PHASE 6: FULL RAG PIPELINE (15 minutes)
# =============================================================================

print("\n" + "=" * 70)
print("PHASE 6: FULL RAG PIPELINE — Retrieval + Prompt Construction")
print("=" * 70)

def rag_query(question, retriever, top_k=4):
    """Full RAG pipeline: retrieve + construct prompt for LLM"""
    
    # Retrieve relevant chunks
    results = retriever.invoke(question)
    
    # Build context from chunks
    context_parts = []
    for i, doc in enumerate(results):
        context_parts.append(f"[Source: {doc.metadata['title']}]\n{doc.page_content}")
    
    context = "\n\n---\n\n".join(context_parts)
    sources = list(set(doc.metadata['title'] for doc in results))
    urls = list(set(doc.metadata.get('url', '') for doc in results))
    
    # Construct the prompt that would be sent to an LLM
    prompt = f"""You are a supply chain expert assistant. Answer the question using ONLY 
the context provided below. If the answer is not in the context, say 
"I don't have enough information from the retrieved documents."
Cite the source article when possible.

CONTEXT:
{context}

QUESTION: {question}

ANSWER:"""
    
    return {
        'question': question,
        'context_chunks': len(results),
        'sources': sources,
        'urls': urls,
        'prompt': prompt,
        'prompt_tokens_approx': len(prompt) // 4,  # rough token estimate
        'context_preview': context[:500]
    }


# Run full RAG pipeline
rag_questions = [
    "What causes the bullwhip effect and how can it be reduced?",
    "What is the formula for Economic Order Quantity and what do the variables mean?",
    "How does Just-in-Time differ from traditional manufacturing?",
    "What are the five phases of Six Sigma (DMAIC)?",
    "What is safety stock and when should you increase it?",
    "How are petroleum products refined from crude oil?",
    "What is Sales and Operations Planning and what are its benefits?",
    "How does Apache Spark process large datasets?",
    "What is the difference between a data warehouse and a data lake?",
    "What is vendor-managed inventory and what are its advantages?",
]

for q in rag_questions:
    result = rag_query(q, retriever)
    print(f"{'='*60}")
    print(f"QUESTION: {result['question']}")
    print(f"SOURCES: {result['sources']}")
    print(f"PROMPT SIZE: ~{result['prompt_tokens_approx']} tokens")
    print(f"CONTEXT PREVIEW:")
    print(f"  {result['context_preview'][:300]}...")
    print()


# =============================================================================
# PHASE 7: WITH ACTUAL LLM (OPTIONAL)
# =============================================================================

print("\n" + "=" * 70)
print("PHASE 7: CONNECTING AN LLM (Optional)")
print("=" * 70)

print("""
The retrieval pipeline above works perfectly. To add actual answer 
GENERATION, connect one of these LLMs:

OPTION 1: OpenAI GPT (needs API key, ~$0.01 per query)
  pip install langchain-openai
  from langchain_openai import ChatOpenAI
  llm = ChatOpenAI(model="gpt-4o-mini", api_key="sk-...")

OPTION 2: Anthropic Claude (needs API key)
  pip install langchain-anthropic  
  from langchain_anthropic import ChatAnthropic
  llm = ChatAnthropic(model="claude-sonnet-4-20250514", api_key="sk-ant-...")

OPTION 3: Ollama (FREE, runs locally, no API key)
  Install from https://ollama.ai
  Terminal: ollama pull llama3
  from langchain_community.llms import Ollama
  llm = Ollama(model="llama3")

Then create the full chain:
  qa_chain = RetrievalQA.from_chain_type(
      llm=llm,
      chain_type="stuff",
      retriever=retriever,
      return_source_documents=True
  )
  answer = qa_chain.invoke({"query": "What is the bullwhip effect?"})
  print(answer['result'])
""")

# Try free local model if available
try:
    from transformers import pipeline as hf_pipeline
    from langchain_huggingface import HuggingFacePipeline
    
    print("Loading free local LLM (flan-t5-base — small but works)...")
    pipe = hf_pipeline("text2text-generation", model="google/flan-t5-base",
                       max_length=256, do_sample=False)
    llm = HuggingFacePipeline(pipeline=pipe)
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )
    
    print("\nRAG with actual LLM generation:\n")
    demo_questions = [
        "What is the bullwhip effect?",
        "What is Economic Order Quantity?",
        "What is Just-in-Time manufacturing?",
        "What is Six Sigma?",
        "How does an oil refinery work?",
    ]
    
    for q in demo_questions:
        result = qa_chain.invoke({"query": q})
        sources = list(set(d.metadata['title'] for d in result['source_documents']))
        print(f"Q: {q}")
        print(f"A: {result['result']}")
        print(f"Sources: {sources}")
        print()
    
except Exception as e:
    print(f"Free local LLM not available: {type(e).__name__}")
    print("Retrieval pipeline works perfectly — add an LLM for generation.")


# =============================================================================
# PHASE 8: RETRIEVAL EVALUATION (10 minutes)
# =============================================================================

print("\n" + "=" * 70)
print("PHASE 8: RETRIEVAL QUALITY EVALUATION")
print("=" * 70)

# Test cases: question → expected Wikipedia article
test_cases = [
    {"question": "What is the bullwhip effect?", "expected": "Bullwhip effect"},
    {"question": "How do you calculate EOQ?", "expected": "Economic order quantity"},
    {"question": "What is JIT manufacturing?", "expected": "Just-in-time manufacturing"},
    {"question": "Explain Six Sigma DMAIC", "expected": "Six Sigma"},
    {"question": "What is safety stock formula?", "expected": "Safety stock"},
    {"question": "What is S&OP process?", "expected": "Sales and operations planning"},
    {"question": "How does lean manufacturing work?", "expected": "Lean manufacturing"},
    {"question": "What is ERP system?", "expected": "Enterprise resource planning"},
    {"question": "What is a data warehouse?", "expected": "Data warehouse"},
    {"question": "How does Apache Spark work?", "expected": "Apache Spark"},
    {"question": "What is ETL pipeline?", "expected": "Extract, transform, load"},
    {"question": "What is LPG used for?", "expected": "Liquefied petroleum gas"},
    {"question": "How does oil refining work?", "expected": "Oil refinery"},
    {"question": "What is procurement?", "expected": "Procurement"},
    {"question": "What is TQM?", "expected": "Total quality management"},
]

print(f"Evaluating retrieval accuracy on {len(test_cases)} test cases...\n")

hits_at_1 = 0
hits_at_3 = 0
hits_at_4 = 0
reciprocal_ranks = []

for tc in test_cases:
    results = retriever.invoke(tc["question"])
    titles = [d.metadata['title'] for d in results]
    
    # Check if expected article is in results
    found_at = -1
    for i, title in enumerate(titles):
        if tc["expected"].lower() in title.lower() or title.lower() in tc["expected"].lower():
            found_at = i
            break
    
    hit_1 = found_at == 0
    hit_3 = 0 <= found_at < 3
    hit_4 = found_at >= 0
    
    hits_at_1 += hit_1
    hits_at_3 += hit_3
    hits_at_4 += hit_4
    reciprocal_ranks.append(1/(found_at+1) if found_at >= 0 else 0)
    
    status = f"Rank {found_at+1}" if found_at >= 0 else "MISS"
    print(f"  Q: {tc['question'][:45]:45s} Expected: {tc['expected']:30s} {status}")

n = len(test_cases)
mrr = sum(reciprocal_ranks) / n

print(f"\nRETRIEVAL METRICS:")
print(f"  Hit Rate @1: {hits_at_1/n:.0%} ({hits_at_1}/{n}) — correct article is #1 result")
print(f"  Hit Rate @3: {hits_at_3/n:.0%} ({hits_at_3}/{n}) — correct article in top 3")
print(f"  Hit Rate @4: {hits_at_4/n:.0%} ({hits_at_4}/{n}) — correct article in top 4")
print(f"  MRR (Mean Reciprocal Rank): {mrr:.3f}")
print(f"    (MRR = 1.0 means correct article is always #1)")
print(f"    (MRR = 0.5 means correct article averages #2)")


# =============================================================================
# PHASE 9: ADVANCED — SIMILARITY SCORE ANALYSIS
# =============================================================================

print("\n" + "=" * 70)
print("PHASE 9: SIMILARITY SCORE ANALYSIS")
print("=" * 70)

# Use similarity_search_with_score to see actual distances
sample_queries = [
    "What causes the bullwhip effect in supply chains?",
    "How is crude oil processed in a refinery?",
    "What is the DMAIC methodology in Six Sigma?",
]

for query in sample_queries:
    results_with_scores = vectorstore.similarity_search_with_score(query, k=5)
    
    print(f"\nQuery: '{query}'")
    print(f"  {'Rank':<5} {'Score':<8} {'Source':<35} {'Preview'}")
    print(f"  {'-'*90}")
    
    for i, (doc, score) in enumerate(results_with_scores):
        preview = doc.page_content[:60].strip().replace('\n', ' ')
        print(f"  {i+1:<5} {score:<8.4f} {doc.metadata['title'][:35]:<35} {preview}...")

print(f"""
SCORE INTERPRETATION:
  Lower score = MORE similar (it's actually DISTANCE, not similarity)
  Score < 0.5: Very relevant match
  Score 0.5-1.0: Moderately relevant
  Score > 1.0: Weakly relevant
  
  The retriever returns the K chunks with LOWEST distance scores.
""")


# =============================================================================
# PHASE 10: SUMMARY
# =============================================================================

print("\n" + "=" * 70)
print("     PROJECT 20 COMPLETE — RAG ON REAL WIKIPEDIA DATA")
print("=" * 70)
print(f"""
RAG PIPELINE ON REAL DATA:
  Source: {len(documents)} Wikipedia articles on supply chain topics
  Total content: {total_chars:,} characters from live Wikipedia
  Chunks: {len(chunks)} (800 chars each, 150 overlap)
  Embeddings: all-MiniLM-L6-v2 (384 dimensions, local)
  Vector store: ChromaDB ({len(chunks)} vectors)
  Retrieval accuracy: Hit@4 = {hits_at_4/n:.0%}, MRR = {mrr:.3f}

RAG ARCHITECTURE:
  Wikipedia Articles → Chunk (RecursiveCharacterTextSplitter)
    → Embed (all-MiniLM-L6-v2) → Store (ChromaDB)
    → Query → Semantic Search (cosine similarity)
    → Top K chunks → Construct Prompt → LLM generates answer

TOPICS COVERED:
  Supply chain, demand forecasting, inventory (EOQ, safety stock),
  S&OP, bullwhip effect, JIT, lean, Six Sigma, TQM, ERP, MRP,
  warehouse management, logistics, procurement, VMI, cross-docking,
  supply chain risk, petroleum industry, oil refinery, LPG,
  Apache Spark, ETL, data warehouse

KEY INTERVIEW ANSWERS:
  * "I built a RAG system on 25 real Wikipedia articles covering supply
     chain management topics. The system chunks articles, embeds them
     into 384-dimensional vectors using HuggingFace, stores in ChromaDB,
     and retrieves the most relevant context for any natural language
     question using cosine similarity semantic search."

  * "RAG eliminates LLM hallucination by grounding answers in retrieved
     documents. The key design decisions are chunk size (800 chars for
     Wikipedia's longer paragraphs), overlap (150 chars to preserve
     boundary context), and top-K (4 chunks balances context vs noise)."

  * "I evaluated retrieval quality with Hit Rate and MRR metrics on
     15 test cases with known correct sources. Hit Rate @4 was {hits_at_4/n:.0%}
     and MRR was {mrr:.3f}, confirming the semantic search accurately
     finds relevant content."
""")
print("=" * 70)
