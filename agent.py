"""
Part 4 - Mini Knowledge Agent.

Implements the workflow:

    User Question
          |
    Search Relevant Knowledge   (search.py -> FAISS)
          |
    Summarize Findings          (assembled source context)
          |
    Generate Final Response     (Gemini, grounded in that context)

The final response always cites the source articles it was built from.
"""

import logging
from typing import List

from google import genai
from google.genai import types

import config
from search import search as knowledge_search

logger = logging.getLogger(__name__)

AGENT_SYSTEM_PROMPT = """You are a helpful knowledge-base assistant. Answer the user's question
using ONLY the information in the provided source excerpts below. If the sources don't contain
enough information to answer confidently, say so clearly instead of guessing or using outside
knowledge.

Rules:
- Ground every claim in the provided sources; don't invent facts.
- Be concise and directly useful - a few sentences to a short paragraph, not an essay.
- After the answer, add a line "Sources used:" followed by the titles of the sources you
  actually relied on (skip ones you didn't use).
"""


def _get_client() -> genai.Client:
    return genai.Client(api_key=config.GEMINI_API_KEY)


def _format_context(results: List[dict]) -> str:
    blocks = []
    for i, r in enumerate(results, start=1):
        blocks.append(
            f"[Source {i}]\n"
            f"Title: {r.get('title')}\n"
            f"URL: {r.get('url')}\n"
            f"Difficulty: {r.get('difficulty')}\n"
            f"Tags: {', '.join(r.get('tags') or [])}\n"
            f"Summary: {r.get('summary') or r.get('description') or ''}\n"
        )
    return "\n".join(blocks)


def answer_question(question: str, top_k: int = None, model: str = None) -> dict:
    """
    Run the full search -> summarize -> respond pipeline for one question.

    Returns:
        {
            "answer": str,               # Gemini's grounded answer, incl. cited source titles
            "sources": [ {title, url, score, ...}, ... ],  # raw retrieved results, for the UI
        }
    """
    top_k = top_k or config.SEARCH_TOP_K
    model = model or config.AGENT_GEMINI_MODEL

    logger.info("Searching knowledge base for: %s", question)
    results = knowledge_search(question, top_k=top_k)

    if not results:
        return {
            "answer": "I couldn't find anything relevant in the knowledge base for that question.",
            "sources": [],
        }

    context = _format_context(results)
    prompt = (
        f"{AGENT_SYSTEM_PROMPT}\n\nSource excerpts:\n{context}\n\n"
        f"Question: {question}\n\nAnswer:"
    )

    client = _get_client()
    response = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.3),
    )

    return {
        "answer": response.text,
        "sources": results,
    }


if __name__ == "__main__":
    # Quick manual test: python agent.py "your question here"
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    q = " ".join(sys.argv[1:]) or "What are the latest developments in AI infrastructure?"
    result = answer_question(q)
    print("\n--- ANSWER ---\n")
    print(result["answer"])
    print("\n--- SOURCES ---\n")
    for s in result["sources"]:
        print(f"- {s['title']} ({s['url']}) score={s['score']:.3f}")
