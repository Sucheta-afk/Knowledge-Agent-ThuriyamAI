"""
Configuration for the OpenAI Blog scraper.

All values can be overridden via environment variables or a `.env` file
(see .env.example). Sensible defaults are provided so the project runs
out of the box against a local MongoDB instance.
"""

import os

from dotenv import load_dotenv

load_dotenv()  # loads variables from a .env file if present

# --- MongoDB settings ---------------------------------------------------
# Expected to be a MongoDB Atlas connection string, e.g.:
#   mongodb+srv://<username>:<password>@<cluster-name>.xxxxx.mongodb.net/?retryWrites=true&w=majority
# Get this from Atlas: Database > Connect > Drivers > Python.
# There's no built-in default here since Atlas credentials are unique to
# your cluster - set MONGO_URI in your .env file.
MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME", "openai_blog")
MONGO_COLLECTION_NAME = os.getenv("MONGO_COLLECTION_NAME", "articles")

if not MONGO_URI:
    raise RuntimeError(
        "MONGO_URI is not set. Copy .env.example to .env and set MONGO_URI to "
        "your MongoDB Atlas connection string (Atlas UI: Database > Connect > "
        "Drivers > Python)."
    )

# --- Source settings ------------------------------------------------------
# The OpenAI News RSS feed is the most reliable list of blog posts: it is
# stable, gives us title/link/description/date without needing to render
# JavaScript, and is far less likely to break than scraping the paginated
# /news/ listing page.
RSS_FEED_URL = os.getenv("RSS_FEED_URL", "https://openai.com/news/rss.xml")

# --- HTTP settings --------------------------------------------------------
REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "20"))
REQUEST_DELAY_SECONDS = float(os.getenv("REQUEST_DELAY_SECONDS", "1.5"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
USER_AGENT = os.getenv(
    "USER_AGENT",
    "Mozilla/5.0 (compatible; OpenAIBlogScraper/1.0; "
    "+https://example.com/bot-info)",
)

# --- Run settings -----------------------------------------------------
# 0 (or unset) means "no limit" - scrape every entry found in the feed.
MAX_ARTICLES = int(os.getenv("MAX_ARTICLES", "0"))

# --- Gemini API settings (Part 2: enrichment) ------------------------
# Get a free key from Google AI Studio: https://aistudio.google.com/apikey
# Not required at import time (Part 1 scraping doesn't need it) - validated
# in gemini_enricher.py when enrichment actually runs.
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_REQUEST_DELAY_SECONDS = float(os.getenv("GEMINI_REQUEST_DELAY_SECONDS", "4"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "5"))
GEMINI_MAX_CONTENT_CHARS = int(os.getenv("GEMINI_MAX_CONTENT_CHARS", "12000"))

# --- Vector store settings (Part 3: embeddings + FAISS) ----------------
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2")
VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", "vector_store")
VECTOR_STORE_INDEX_PATH = os.path.join(VECTOR_STORE_DIR, "faiss.index")
VECTOR_STORE_METADATA_PATH = os.path.join(VECTOR_STORE_DIR, "metadata.pkl")
SEARCH_TOP_K = int(os.getenv("SEARCH_TOP_K", "5"))

# --- Agent settings (Part 4: search -> summarize -> respond) -----------
AGENT_GEMINI_MODEL = os.getenv("AGENT_GEMINI_MODEL", GEMINI_MODEL)