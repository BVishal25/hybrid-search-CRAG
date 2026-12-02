# Hybrid Search CRAG

A Corrective Retrieval-Augmented Generation (**CRAG**) system powered by **Qdrant** hybrid search (dense + sparse BM25 with Reciprocal Rank Fusion), **Cross-Encoder** reranking, **FastMCP**, and **LangGraph** with **Tavily** web search fallback.

The sample corpus in `data/raw/` contains Tamil Nadu Registration Law gazette PDFs, indexed into a local Qdrant vector store and queried through a Model Context Protocol (MCP) server.

## Features

- **Hybrid Retrieval + Reranking**: Combines `BAAI/bge-small-en-v1.5` (384-d cosine) dense embeddings and `Qdrant/BM25` sparse vectors using Qdrant RRF fusion, followed by `cross-encoder/ms-marco-MiniLM-L-6-v2` reranking.
- **MCP Tool Server**: Exposes `search_knowledge_base` via `FastMCP` over HTTP (`http://localhost:8080/mcp`) with non-blocking `asyncio.to_thread` execution.
- **Corrective RAG Workflow (LangGraph)**:
  - Retrieves candidate chunks from the FastMCP server.
  - Concurrently grades every retrieved chunk for relevance (`yes` / `no`).
  - Assigns retrieval confidence (`CORRECT`, `AMBIGUOUS`, or `INCORRECT`).
  - Falls back to query rewriting + Tavily web search when local context is partial or insufficient.
- **Standard Python Tooling**: Managed with `uv`, structured as an installable `src/` package with CLI entrypoints, environment-based configuration, and `pytest` unit tests.

## Project Structure

```text
hybrid-search-CRAG/
├── data/
│   └── raw/                          # Source documents (.pdf, .txt, .md)
├── docs/
│   ├── architecture.md               # System design & CRAG flow diagram
│   └── usage.md                      # Configuration & detailed usage guide
├── src/
│   └── hybrid_search_crag/
│       ├── __init__.py
│       ├── config.py                 # Centralized paths & model settings
│       ├── ingest.py                 # Document loader, chunker & Qdrant indexer
│       ├── retriever.py              # Hybrid dense+sparse Qdrant & CrossEncoder search
│       ├── mcp_server.py             # FastMCP HTTP server exposing search_knowledge_base
│       └── agent.py                  # LangGraph CRAG workflow & CLI entrypoint
├── tests/
│   └── test_crag.py                  # Unit tests for ingestion, grading, and routing
├── .env.example                      # Environment variable template
├── .gitignore
├── .python-version
├── langgraph.json                    # LangGraph Studio / CLI configuration
├── pyproject.toml                    # uv project metadata & dependencies
└── README.md
```

## Quickstart

### Prerequisites

- Python `3.14+`
- [`uv`](https://docs.astral.sh/uv/)
- A Google Gemini API key (`GOOGLE_API_KEY`)
- A Tavily API key (`TAVILY_API_KEY`)

### 1. Clone and install dependencies

```bash
git clone https://github.com/BVishal25/hybrid-search-CRAG.git
cd hybrid-search-CRAG
uv sync
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and set GOOGLE_API_KEY and TAVILY_API_KEY
```

### 3. Build the Qdrant hybrid index

```bash
uv run crag-ingest
```

This extracts and chunks files from `data/raw/` into `qdrant_storage/` under the `tamilnadu_registration_laws` collection.

### 4. Start the FastMCP retrieval server

In terminal 1:

```bash
uv run crag-mcp
```

### 5. Run the CRAG agent

In terminal 2, run either **LangGraph Dev Server** (for LangGraph Studio / API):

```bash
uv run langgraph dev
```

Or query directly from the CLI:

```bash
uv run crag-agent "What amendments were made to the Tamil Nadu Registration Act in 2013?"
```

## Development

Run the test suite and linter with `uv`:

```bash
uv run pytest
uv run ruff check src tests
```

## Documentation

- [Architecture Overview](docs/architecture.md)
- [Usage & Configuration Guide](docs/usage.md)
