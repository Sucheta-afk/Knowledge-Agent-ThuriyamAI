"""
FAISS-backed vector store for enriched articles (Part 3).

Stores two things locally, side by side:
  - a FAISS IndexFlatIP (inner product over L2-normalized vectors == cosine
    similarity). Flat/exact search is more than fast enough for a knowledge
    base of this size (hundreds-to-low-thousands of articles) and needs no
    tuning, unlike IVF/HNSW indexes.
  - a parallel metadata list (pickled) so each FAISS row index maps back to
    the original article fields (title, url, summary, tags, ...) needed
    for displaying results and citing sources.
"""

import logging
import os
import pickle
from typing import List, Tuple

import faiss
import numpy as np

import config

logger = logging.getLogger(__name__)


class FAISSVectorStore:
    def __init__(self, dim: int = None):
        self.dim = dim
        self.index = None
        self.metadata: List[dict] = []

    def build(self, embeddings: np.ndarray, metadata: List[dict]):
        """Create a fresh index from a full embeddings matrix + metadata list."""
        if embeddings.shape[0] != len(metadata):
            raise ValueError("embeddings and metadata must have the same length")

        self.dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embeddings)
        self.metadata = metadata
        logger.info("Built FAISS index: %d vectors, dim=%d", self.index.ntotal, self.dim)

    def search(self, query_embedding: np.ndarray, top_k: int = None) -> List[Tuple[dict, float]]:
        """Return up to top_k (metadata, similarity_score) pairs, best match first."""
        if self.index is None:
            raise RuntimeError("Index is empty - call build() or load() first.")
        top_k = top_k or config.SEARCH_TOP_K
        top_k = min(top_k, self.index.ntotal)

        scores, indices = self.index.search(query_embedding, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            results.append((self.metadata[idx], float(score)))
        return results

    def save(self, index_path: str = None, metadata_path: str = None):
        index_path = index_path or config.VECTOR_STORE_INDEX_PATH
        metadata_path = metadata_path or config.VECTOR_STORE_METADATA_PATH
        os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)

        faiss.write_index(self.index, index_path)
        with open(metadata_path, "wb") as f:
            pickle.dump(self.metadata, f)
        logger.info("Saved FAISS index -> %s, metadata -> %s", index_path, metadata_path)

    def load(self, index_path: str = None, metadata_path: str = None) -> "FAISSVectorStore":
        index_path = index_path or config.VECTOR_STORE_INDEX_PATH
        metadata_path = metadata_path or config.VECTOR_STORE_METADATA_PATH

        if not os.path.exists(index_path) or not os.path.exists(metadata_path):
            raise FileNotFoundError(
                f"No vector store found at '{index_path}' / '{metadata_path}'. "
                "Run `python build_vector_index.py` first."
            )

        self.index = faiss.read_index(index_path)
        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)
        self.dim = self.index.d
        logger.info("Loaded FAISS index: %d vectors, dim=%d", self.index.ntotal, self.dim)
        return self
