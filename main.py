"""
Entry point for the OpenAI Blog -> MongoDB ingestion pipeline.

Usage
-----
    python main.py                # scrape every post in the RSS feed
    python main.py --limit 10     # scrape only the 10 most recent posts
    python main.py -v             # verbose (DEBUG) logging
"""

import argparse
import logging

import config
from db import MongoDBHandler
from scraper import scrape_all_articles

logger = logging.getLogger("main")


def setup_logging(verbose: bool = False):
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )


def run(limit: int = None) -> None:
    if limit is not None:
        config.MAX_ARTICLES = limit

    db_handler = MongoDBHandler()
    db_handler.connect()

    inserted = updated = failed = 0
    try:
        for article in scrape_all_articles():
            try:
                result = db_handler.upsert_article(article)
                if result == "inserted":
                    inserted += 1
                else:
                    updated += 1
                logger.info("%-8s %s", result.upper(), article["title"])
            except Exception as exc:
                failed += 1
                logger.error("Failed to store article %s: %s", article.get("url"), exc)
    finally:
        total = db_handler.count_articles()
        db_handler.close()

    logger.info(
        "Done. Inserted=%d Updated=%d Failed=%d | Total documents in collection=%d",
        inserted,
        updated,
        failed,
        total,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Scrape articles from the OpenAI blog and store them in MongoDB."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only scrape the N most recent articles (useful for testing).",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable verbose (DEBUG) logging."
    )
    args = parser.parse_args()

    setup_logging(verbose=args.verbose)
    run(limit=args.limit)


if __name__ == "__main__":
    main()
