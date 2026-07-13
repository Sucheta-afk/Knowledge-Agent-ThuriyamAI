"""
Entry point for Part 3 (ingestion half) - fetch enriched articles from
MongoDB Atlas, embed them locally, and build a FAISS vector index.

Usage
-----
    python build_vector_index.py           # index every enriched article
    python build_vector_index.py --all     # also include un-enriched articles
    python build_vector_index.py -v        # verbose (DEBUG) logging
"""

import argparse
import logging

from db import MongoDBHandler
from embeddings import build_document_text, embed_texts

logger = logging.getLogger("build_vector_index")


def setup_logging(verbose: bool = False):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def _to_metadata(article: dict) -> dict:
    """Slim a full Mongo document down to what search results need to display/cite."""
    enrichment = article.get("enrichment") or {}
    return {
        "id": str(article.get("_id")),
        "title": article.get("title"),
        "url": article.get("url"),
        "published_date": article.get("published_date"),
        "description": article.get("description"),
        "summary": enrichment.get("summary"),
        "tags": enrichment.get("tags", []),
        "difficulty": enrichment.get("difficulty"),
        "primary_topic": enrichment.get("primary_topic"),
        "content_type": enrichment.get("content_type"),
        "key_entities": enrichment.get("key_entities", []),
    }


def run(include_unenriched: bool = False):
    from vector_store import FAISSVectorStore  # local import: faiss/torch are slow to import

    db_handler = MongoDBHandler()
    db_handler.connect()

    query = {} if include_unenriched else {"enrichment.summary": {"$exists": True}}
    articles = list(db_handler.collection.find(query))
    db_handler.close()

    if not articles:
        logger.warning(
            "No articles found to index. Run main.py then enrich.py first "
            "(or pass --all to index un-enriched articles too)."
        )
        return

    logger.info("Fetched %d article(s) from MongoDB", len(articles))

    texts = [build_document_text(a) for a in articles]
    metadata = [_to_metadata(a) for a in articles]

    logger.info("Embedding %d document(s) locally...", len(texts))
    embeddings = embed_texts(texts)

    store = FAISSVectorStore()
    store.build(embeddings, metadata)
    store.save()

    logger.info("Vector index build complete: %d document(s) indexed.", len(metadata))


def main():
    parser = argparse.ArgumentParser(
        description="Build a FAISS vector index from enriched MongoDB articles."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        dest="include_unenriched",
        help="Include articles that haven't been enriched yet (embeds title/description only).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose (DEBUG) logging."
    )
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    run(include_unenriched=args.include_unenriched)


if __name__ == "__main__":
    main()
