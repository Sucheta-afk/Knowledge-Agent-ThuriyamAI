"""
Part 3 - Knowledge search.

Thin, reusable layer on top of the FAISS vector store: embed the user's
question, run similarity search, and return ranked results with enough
metadata to cite sources.
"""

import logging
from typing import List

import config
from embeddings import embed_query
from vector_store import FAISSVectorStore

logger = logging.getLogger(__name__)

_store = None


def get_store() -> FAISSVectorStore:
    """Lazily load (and cache) the FAISS index for the lifetime of the process."""
    global _store
    if _store is None:
        _store = FAISSVectorStore().load()
    return _store


def search(query: str, top_k: int = None) -> List[dict]:
    """
    Run semantic search for `query`, returning a list of result dicts
    (all metadata fields plus a "score" float), ordered best-match first.
    """
    top_k = top_k or config.SEARCH_TOP_K
    store = get_store()
    query_embedding = embed_query(query)

    results = []
    for meta, score in store.search(query_embedding, top_k=top_k):
        result = dict(meta)
        result["score"] = score
        results.append(result)
    return results


if __name__ == "__main__":
    # Quick manual test: python search.py "your question here"
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    q = " ".join(sys.argv[1:]) or "What are the latest developments in AI infrastructure?"
    for r in search(q):
        print(f"{r['score']:.3f}  {r['title']}  ({r['url']})")
