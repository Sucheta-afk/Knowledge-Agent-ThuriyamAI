"""
Part 2 - Knowledge processing / enrichment.

Reads articles already stored in MongoDB (by the Part 1 scraper) and uses
the Gemini API to generate structured metadata for each one:

  - summary                          concise 2-4 sentence summary
  - tags                             topical tags/categories for retrieval
  - difficulty                       Beginner / Intermediate / Advanced
  - primary_topic                    single main theme
  - content_type                     kind of post (announcement, research, ...)
  - key_entities                     notable products/companies/models mentioned
  - estimated_reading_time_minutes   extra metadata useful for retrieval/UX

Enrichment fields are written back onto the same MongoDB document rather
than a separate collection, so a single `find_one({"url": ...})` returns
both the raw scrape and the enriched metadata.

Uses the current `google-genai` SDK (the `google-generativeai` package is
deprecated) with a Pydantic response schema, so the model's JSON output is
validated automatically instead of being parsed by hand.
"""

import logging
import time
from typing import List, Literal, Optional

from google import genai
from google.genai import types
from google.genai.errors import ClientError, ServerError
from pydantic import BaseModel, Field

import config

logger = logging.getLogger(__name__)


class ArticleEnrichment(BaseModel):
    """Structured metadata generated for a single article."""

    summary: str = Field(description="A concise 2-4 sentence summary of the article.")
    tags: List[str] = Field(
        description="3-7 relevant topical tags/categories (e.g. 'LLM', 'safety', 'enterprise')."
    )
    difficulty: Literal["Beginner", "Intermediate", "Advanced"] = Field(
        description="How much prior technical knowledge a reader needs to understand the article."
    )
    primary_topic: str = Field(
        description="The single main topic/theme of the article, e.g. 'Model Release', 'Partnership'."
    )
    content_type: str = Field(
        description=(
            "The kind of post, e.g. 'Product Announcement', 'Research', "
            "'Customer Story', 'Policy', 'Safety Update', 'Engineering Deep Dive'."
        )
    )
    key_entities: List[str] = Field(
        description="Notable named entities mentioned: products, companies, people, model names."
    )
    estimated_reading_time_minutes: int = Field(
        description="Estimated reading time in minutes, based on the article's length."
    )


ENRICHMENT_PROMPT = """You are helping build a searchable knowledge base of blog articles.
Given the article title, description, and content below, produce structured metadata that
improves categorization and retrieval. Be concise and accurate, and base every field only
on the given text - do not invent facts that aren't supported by it.

Title: {title}
Description: {description}
Content:
\"\"\"
{content}
\"\"\"
"""


def _get_client() -> genai.Client:
    return genai.Client(api_key=config.GEMINI_API_KEY)


def build_prompt(article: dict) -> str:
    content = (article.get("content") or "")[: config.GEMINI_MAX_CONTENT_CHARS]
    return ENRICHMENT_PROMPT.format(
        title=article.get("title") or "",
        description=article.get("description") or "",
        content=content or "(no content available)",
    )


def enrich_article(
    client: genai.Client, article: dict, model: str = None
) -> Optional[dict]:
    """
    Call Gemini to generate structured enrichment metadata for one article.

    Returns a plain dict matching ArticleEnrichment, or None if enrichment
    failed after all retries.
    """
    model = model or config.GEMINI_MODEL
    prompt = build_prompt(article)

    for attempt in range(1, config.GEMINI_MAX_RETRIES + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ArticleEnrichment,
                    temperature=0.2,
                ),
            )
            parsed: ArticleEnrichment = response.parsed
            if parsed is None:
                raise ValueError("Gemini response did not contain valid structured output")
            return parsed.model_dump()

        except (ClientError, ServerError) as exc:
            code = getattr(exc, "code", None)
            transient = code in (429, 500, 503) or "RESOURCE_EXHAUSTED" in str(exc)
            if transient and attempt < config.GEMINI_MAX_RETRIES:
                wait = min(2 ** attempt, 60)
                logger.warning(
                    "Transient Gemini error (code=%s) on %s, retrying in %ds (attempt %d/%d)",
                    code,
                    article.get("url"),
                    wait,
                    attempt,
                    config.GEMINI_MAX_RETRIES,
                )
                time.sleep(wait)
                continue
            logger.error("Gemini API error for %s: %s", article.get("url"), exc)
            return None

        except Exception as exc:
            logger.error("Failed to enrich %s: %s", article.get("url"), exc)
            return None

    logger.error(
        "Giving up on %s after %d retries", article.get("url"), config.GEMINI_MAX_RETRIES
    )
    return None


def enrich_articles(articles: list, model: str = None, delay: float = None):
    """
    Generator: enrich a list of article dicts one at a time, yielding
    (article, enrichment_dict_or_None) pairs. Respects a delay between
    calls to stay within free-tier rate limits.
    """
    client = _get_client()
    delay = config.GEMINI_REQUEST_DELAY_SECONDS if delay is None else delay

    for i, article in enumerate(articles, start=1):
        logger.info("[%d/%d] Enriching: %s", i, len(articles), article.get("title"))
        enrichment = enrich_article(client, article, model=model)
        yield article, enrichment
        if i < len(articles):
            time.sleep(delay)
