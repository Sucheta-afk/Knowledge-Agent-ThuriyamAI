"""
Core scraping logic for the OpenAI blog (openai.com/news).

Strategy
--------
1. Pull the list of blog posts (title, url, description, published date)
   from the official RSS feed at https://openai.com/news/rss.xml. This is
   far more stable than scraping the JS-paginated /news/ listing page.
2. Visit each article URL and parse the server-rendered HTML with
   BeautifulSoup to pull the meta description and, via `readability-lxml`,
   the main article body text.

The OpenAI blog is server-rendered (Next.js), so a plain `requests` call
returns full HTML content - no headless browser is required.
"""

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import feedparser
import requests
from bs4 import BeautifulSoup
from readability import Document
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config

logger = logging.getLogger(__name__)

HEADERS = {"User-Agent": config.USER_AGENT}


def _build_session() -> requests.Session:
    """Requests session with basic retry/backoff for transient errors."""
    session = requests.Session()
    retries = Retry(
        total=config.MAX_RETRIES,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update(HEADERS)
    return session


SESSION = _build_session()


def fetch_feed_entries() -> list:
    """Fetch and parse the OpenAI blog RSS feed.

    Returns a list of dicts with: title, url, description, published_date,
    category.
    """
    logger.info("Fetching RSS feed: %s", config.RSS_FEED_URL)
    resp = SESSION.get(config.RSS_FEED_URL, timeout=config.REQUEST_TIMEOUT)
    resp.raise_for_status()

    feed = feedparser.parse(resp.content)
    if feed.bozo and not feed.entries:
        raise RuntimeError(f"Failed to parse RSS feed: {feed.bozo_exception}")

    entries = []
    for entry in feed.entries:
        entries.append(
            {
                "title": entry.get("title", "").strip(),
                "url": entry.get("link", "").strip(),
                "description": entry.get("summary", "").strip() or None,
                "published_date": _parse_feed_date(entry),
                "category": entry.get("category", None),
            }
        )

    if config.MAX_ARTICLES and config.MAX_ARTICLES > 0:
        entries = entries[: config.MAX_ARTICLES]

    logger.info("Found %d entries in RSS feed", len(entries))
    return entries


def _parse_feed_date(entry) -> Optional[datetime]:
    """Convert feedparser's parsed pubDate struct into a timezone-aware datetime."""
    parsed = getattr(entry, "published_parsed", None)
    if parsed:
        return datetime(*parsed[:6], tzinfo=timezone.utc)
    return None


def fetch_article_html(url: str) -> Optional[str]:
    """Download the raw HTML for an article page."""
    try:
        resp = SESSION.get(url, timeout=config.REQUEST_TIMEOUT)
        resp.raise_for_status()
        return resp.text
    except requests.RequestException as exc:
        logger.warning("Failed to fetch %s: %s", url, exc)
        return None


def extract_meta_description(soup: BeautifulSoup) -> Optional[str]:
    """Pull the <meta name="description"> tag, falling back to og:description."""
    tag = soup.find("meta", attrs={"name": "description"})
    if tag and tag.get("content"):
        return tag["content"].strip()

    tag = soup.find("meta", attrs={"property": "og:description"})
    if tag and tag.get("content"):
        return tag["content"].strip()

    return None


def extract_title(soup: BeautifulSoup) -> Optional[str]:
    """Pull the article title, preferring og:title, then <h1>, then <title>."""
    tag = soup.find("meta", attrs={"property": "og:title"})
    if tag and tag.get("content"):
        return tag["content"].strip()

    h1 = soup.find("h1")
    if h1 and h1.get_text(strip=True):
        return h1.get_text(strip=True)

    if soup.title and soup.title.get_text(strip=True):
        # OpenAI page titles look like "Introducing GPT-5.5 | OpenAI"
        return soup.title.get_text(strip=True).split("|")[0].strip()

    return None


def extract_main_content(html: str) -> str:
    """
    Extract the main readable body text of the article.

    Primary method: `readability-lxml`, a general-purpose "reader mode"
    algorithm that works well across different page layouts and degrades
    gracefully if OpenAI changes their page markup.

    Fallback: a manual search for <article>/<main>, stripping nav/footer
    boilerplate, if readability comes back empty or too short.
    """
    try:
        doc = Document(html)
        content_html = doc.summary(html_partial=True)
        text = BeautifulSoup(content_html, "lxml").get_text(separator="\n", strip=True)
        if text and len(text) > 200:
            return text
    except Exception as exc:  # readability can raise on malformed pages
        logger.debug("readability extraction failed, falling back: %s", exc)

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()

    container = soup.find("article") or soup.find("main") or soup.body
    if not container:
        return ""

    blocks = container.find_all(["p", "h2", "h3", "li"])
    paragraphs = [b.get_text(" ", strip=True) for b in blocks]
    return "\n".join(p for p in paragraphs if p)


def scrape_article(entry: dict) -> Optional[dict]:
    """Fetch and parse a single article, combining RSS metadata with page content."""
    url = entry["url"]
    html = fetch_article_html(url)
    if html is None:
        return None

    soup = BeautifulSoup(html, "lxml")

    title = entry.get("title") or extract_title(soup)
    description = extract_meta_description(soup) or entry.get("description")
    content = extract_main_content(html)

    if not content:
        logger.warning("No content extracted for %s", url)

    return {
        "title": title,
        "url": url,
        "published_date": entry.get("published_date"),
        "description": description,
        "content": content,
        "category": entry.get("category"),
    }


def scrape_all_articles(delay: float = None):
    """
    Generator yielding one scraped article dict at a time.

    Fetches the RSS feed once, then visits each article page in turn with a
    polite delay between requests.
    """
    delay = config.REQUEST_DELAY_SECONDS if delay is None else delay
    entries = fetch_feed_entries()

    for i, entry in enumerate(entries, start=1):
        logger.info("[%d/%d] Scraping: %s", i, len(entries), entry["url"])
        article = scrape_article(entry)
        if article is not None:
            yield article
        time.sleep(delay)
