"""
MongoDB persistence layer.

Each article is stored as its own document in the configured collection,
keyed (uniquely) by its URL. Re-running the scraper will update existing
articles in place rather than creating duplicates.
"""

import logging
from datetime import datetime, timezone

from pymongo import ASCENDING, MongoClient
from pymongo.errors import ConfigurationError, OperationFailure, PyMongoError, ServerSelectionTimeoutError

import config

logger = logging.getLogger(__name__)


class MongoDBHandler:
    """Small wrapper around a pymongo collection for article storage."""

    def __init__(self, uri: str = None, db_name: str = None, collection_name: str = None):
        self.uri = uri or config.MONGO_URI
        self.db_name = db_name or config.MONGO_DB_NAME
        self.collection_name = collection_name or config.MONGO_COLLECTION_NAME
        self.client = None
        self.collection = None

    def connect(self):
        """Open the MongoDB Atlas connection and ensure indexes exist."""
        self.client = MongoClient(self.uri, serverSelectionTimeoutMS=8000)
        # Fail fast with a clear, actionable error if Atlas isn't reachable.
        try:
            self.client.admin.command("ping")
        except ServerSelectionTimeoutError as exc:
            raise RuntimeError(
                "Could not reach MongoDB Atlas within the timeout. Common causes: "
                "your current IP isn't in Atlas's Network Access allowlist "
                "(Atlas UI: Security > Network Access > Add IP Address, or "
                "0.0.0.0/0 for 'allow from anywhere' during testing), or the "
                "cluster is paused."
            ) from exc
        except OperationFailure as exc:
            raise RuntimeError(
                "MongoDB Atlas authentication failed. Double-check the username "
                "and password in MONGO_URI (Atlas UI: Database > Connect > "
                "Drivers > Python), and that the database user has read/write "
                "permissions."
            ) from exc
        except ConfigurationError as exc:
            raise RuntimeError(
                "Invalid MongoDB Atlas connection string. It should look like "
                "mongodb+srv://<user>:<password>@<cluster>.mongodb.net/"
                "?retryWrites=true&w=majority"
            ) from exc

        db = self.client[self.db_name]
        self.collection = db[self.collection_name]
        # URL uniquely identifies an article -> prevents duplicate documents
        # across multiple scraper runs.
        self.collection.create_index([("url", ASCENDING)], unique=True)

        logger.info(
            "Connected to MongoDB (db=%s, collection=%s)",
            self.db_name,
            self.collection_name,
        )
        return self.collection

    def close(self):
        if self.client is not None:
            self.client.close()
            logger.info("MongoDB connection closed")

    def upsert_article(self, article: dict) -> str:
        """
        Insert a new article or update an existing one (matched by URL).

        Returns "inserted" or "updated".
        """
        if self.collection is None:
            raise RuntimeError("call connect() before upsert_article()")

        url = article["url"]
        now = datetime.now(timezone.utc)

        # `scraped_at` always reflects the most recent scrape time.
        article["scraped_at"] = now

        existing = self.collection.find_one({"url": url}, {"first_scraped_at": 1})

        if existing is None:
            article["first_scraped_at"] = now
            try:
                self.collection.insert_one(article)
                return "inserted"
            except PyMongoError as exc:
                # Handles a rare race condition where another process
                # inserted the same URL between find_one() and insert_one().
                logger.warning("Insert failed (%s), retrying as update: %s", url, exc)

        article.setdefault(
            "first_scraped_at", existing.get("first_scraped_at", now) if existing else now
        )
        self.collection.update_one({"url": url}, {"$set": article}, upsert=True)
        return "updated"

    def count_articles(self) -> int:
        if self.collection is None:
            raise RuntimeError("call connect() before count_articles()")
        return self.collection.count_documents({})
