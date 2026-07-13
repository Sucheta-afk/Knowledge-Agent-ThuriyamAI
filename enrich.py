"""
Entry point for Part 2 - enriching stored articles with Gemini.

Usage
-----
    python enrich.py                 # enrich every article missing enrichment
    python enrich.py --limit 5       # enrich only 5 articles (quick test)
    python enrich.py --force         # re-enrich everything, even if already enriched
    python enrich.py --model gemini-2.5-flash-lite   # use a different model
    python enrich.py -v              # verbose (DEBUG) logging
"""

import argparse
import logging
from datetime import datetime, timezone

import config
from db import MongoDBHandler
from gemini_enricher import enrich_articles

logger = logging.getLogger("enrich")


def setup_logging(verbose: bool = False):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def run(limit: int = None, force: bool = False, model: str = None) -> None:
    db_handler = MongoDBHandler()
    db_handler.connect()

    # Only pick up articles that haven't been enriched yet, unless --force
    # is passed. Matches documents with no "enrichment" field at all, or
    # ones whose enrichment doesn't have a "summary" (e.g. a partial/failed
    # previous run).
    query = {} if force else {"enrichment.summary": {"$exists": False}}
    cursor = db_handler.collection.find(query)
    if limit:
        cursor = cursor.limit(limit)
    articles = list(cursor)

    logger.info("Found %d article(s) to enrich (force=%s)", len(articles), force)
    if not articles:
        db_handler.close()
        return

    enriched_count = failed_count = 0
    try:
        for article, enrichment in enrich_articles(articles, model=model):
            if enrichment is None:
                failed_count += 1
                continue

            db_handler.collection.update_one(
                {"_id": article["_id"]},
                {
                    "$set": {
                        "enrichment": enrichment,
                        "enriched_at": datetime.now(timezone.utc),
                        "enrichment_model": model or config.GEMINI_MODEL,
                    }
                },
            )
            enriched_count += 1
            logger.info(
                "ENRICHED  %-12s %s",
                f"[{enrichment['difficulty']}]",
                article.get("title"),
            )
    finally:
        db_handler.close()

    logger.info("Done. Enriched=%d Failed=%d", enriched_count, failed_count)


def main():
    parser = argparse.ArgumentParser(
        description="Enrich MongoDB-stored articles with Gemini-generated metadata."
    )
    parser.add_argument(
        "--limit", type=int, default=None, help="Only enrich the first N matching articles."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-enrich every article, including ones already enriched.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help=f"Gemini model to use (default: {config.GEMINI_MODEL}).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose (DEBUG) logging."
    )
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    run(limit=args.limit, force=args.force, model=args.model)


if __name__ == "__main__":
    main()
