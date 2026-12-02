# Architecture Overview

This project decouples **hybrid retrieval** (served over MCP) from the **Corrective RAG (CRAG) orchestration graph** (built with LangGraph).

## CRAG Workflow

```mermaid
flowchart TD
    Start([User Query]) --> Retrieve["retrieve_mcp\n(FastMCP Client -> search_knowledge_base)"]
    Retrieve --> Grade["grade_documents\n(Concurrent LLM Relevance Grading)"]
    Grade -->|CORRECT: all docs relevant| Generate["generate\n(Gemini Synthesis)"]
    Grade -->|AMBIGUOUS or INCORRECT| Rewrite["transform_query\n(Web Search Query Rewriter)"]
    Rewrite --> WebSearch["web_search\n(Tavily Search Fallback)"]
    WebSearch --> Generate
    Generate --> End([Final Answer])
```

### Confidence Routing Rules

In `grade_documents_node`, every retrieved chunk is evaluated concurrently via `asyncio.gather` using structured output (`GradeDocument(binary_score: 'yes' | 'no')`):

| Relevant Chunks | `confidence_score` | `web_search_needed` | Next Step & Context Behavior |
| --- | --- | --- | --- |
| All retrieved chunks (`> 0`) | `CORRECT` | `False` | Skips web search and proceeds directly to `generate`. |
| Some retrieved chunks | `AMBIGUOUS` | `True` | Rewrites query, queries Tavily, and **combines** relevant local chunks with web results. |
| Zero chunks (or empty retrieval) | `INCORRECT` | `True` | Rewrites query, queries Tavily, and **replaces** local chunks with web results. |

## Hybrid Search & Reranking Pipeline

1. **Ingestion (`ingest.py`)**:
   - Reads `.pdf`, `.txt`, and `.md` files from `DATA_DIR` (`data/raw/` by default).
   - Splits text with `RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=120)`.
   - Indexes each chunk into a local Qdrant collection (`tamilnadu_registration_laws`) with two named vector spaces:
     - `dense`: `BAAI/bge-small-en-v1.5` (384-dimensional cosine similarity).
     - `sparse`: `Qdrant/BM25` with IDF modifier.
2. **Retrieval (`retriever.py`)**:
   - Prefetches `prefetch_k` candidates (default `20`) from both `dense` and `sparse` indexes and merges them using **Reciprocal Rank Fusion (RRF)**.
   - Reranks the fused candidates using `cross-encoder/ms-marco-MiniLM-L-6-v2` and returns the top `top_k` results.
3. **MCP Exposure (`mcp_server.py`)**:
   - Wraps `HybridRetriever.search` in a `FastMCP` tool named `search_knowledge_base`.
   - Offloads blocking vector search and cross-encoder inference to a worker thread via `asyncio.to_thread` so the HTTP event loop stays non-blocking.
