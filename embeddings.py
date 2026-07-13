"""
Embedding utilities (Part 3: vector search).

Uses a local sentence-transformers model so embedding generation is free
and works fully offline - no API key or network call needed once the
model weights are cached locally (they're downloaded once, on first use).
"""

import logging
from typing import List

import numpy as np
from sentence_transformers import SentenceTransformer

import config

logger = logging.getLogger(__name__)

_model = None


def get_model() -> SentenceTransformer:
    """Lazily load (and cache) the sentence-transformers model."""
    global _model
    if _model is None:
        logger.info("Loading embedding model: %s", config.EMBEDDING_MODEL_NAME)
        _model = SentenceTransformer(config.EMBEDDING_MODEL_NAME)
    return _model


def embed_texts(texts: List[str]) -> np.ndarray:
    """
    Embed a list of strings, returning a (n, dim) float32 array.

    Embeddings are L2-normalized so that inner-product search in FAISS
    (IndexFlatIP) is mathematically equivalent to cosine similarity.
    """
    model = get_model()
    embeddings = model.encode(
        texts,
        show_progress_bar=len(texts) > 20,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return embeddings.astype("float32")


def embed_query(query: str) -> np.ndarray:
    """Embed a single query string -> shape (1, dim), ready for FAISS search."""
    return embed_texts([query])


def build_document_text(article: dict) -> str:
    """
    Build the text that gets embedded for one article.

    Combines the title, description, and enrichment fields (summary, tags,
    primary topic, key entities) when available. These dense, on-topic
    fields tend to produce better retrieval embeddings than raw scraped
    article content, which can be long, noisy, and dilute the signal.
    """
    enrichment = article.get("enrichment") or {}

    parts = [
        article.get("title") or "",
        article.get("description") or "",
        enrichment.get("summary") or "",
        ("Tags: " + ", ".join(enrichment.get("tags", []))) if enrichment.get("tags") else "",
        ("Topic: " + enrichment.get("primary_topic", "")) if enrichment.get("primary_topic") else "",
        ("Key entities: " + ", ".join(enrichment.get("key_entities", [])))
        if enrichment.get("key_entities")
        else "",
    ]
    return "\n".join(p for p in parts if p).strip()
