"""Hybrid dense + sparse Qdrant retriever with optional cross-encoder reranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from sentence_transformers import CrossEncoder

from hybrid_search_crag.config import (
    COLLECTION_NAME,
    CROSS_ENCODER_MODEL,
    DB_PATH,
    DENSE_MODEL,
    SPARSE_MODEL,
)


class HybridRetriever:
    """Performs RRF-fused dense + BM25 search in Qdrant with cross-encoder reranking."""

    def __init__(
        self,
        db_path: str | Path = DB_PATH,
        collection_name: str = COLLECTION_NAME,
        use_reranker: bool = True,
        cross_encoder_model: str = CROSS_ENCODER_MODEL,
    ) -> None:
        """Initialize Qdrant local client and optional cross-encoder reranker."""
        self.client = QdrantClient(path=str(db_path))
        self.collection_name = collection_name
        self.use_reranker = use_reranker
        self.reranker = CrossEncoder(cross_encoder_model) if use_reranker else None

    def search(
        self, query: str, prefetch_k: int = 20, top_k: int = 4
    ) -> list[dict[str, Any]]:
        """Run hybrid search with RRF fusion and optional cross-encoder reranking."""
        fused = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(
                    query=models.Document(text=query, model=DENSE_MODEL),
                    using="dense",
                    limit=prefetch_k,
                ),
                models.Prefetch(
                    query=models.Document(text=query, model=SPARSE_MODEL),
                    using="sparse",
                    limit=prefetch_k,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=prefetch_k,
            with_payload=True,
        ).points

        if not fused:
            return []

        candidates = [
            {
                "text": pt.payload["text"],
                "source": pt.payload["source"],
                "chunk_index": pt.payload["chunk_index"],
                "rrf_score": float(pt.score),
            }
            for pt in fused
            if pt.payload is not None
        ]

        if self.use_reranker and self.reranker is not None and candidates:
            pairs = [[query, c["text"]] for c in candidates]
            rerank_scores = self.reranker.predict(pairs)
            for candidate, score in zip(candidates, rerank_scores):
                candidate["rerank_score"] = float(score)
            candidates.sort(key=lambda item: item["rerank_score"], reverse=True)

        return candidates[:top_k]


# Backwards-compatible alias for the original class name
HybridRetriver = HybridRetriever
