"""Search client abstraction for ResearcherAgent.

Two implementations:

- ``OfflineCorpusSearchClient`` (default): retrieves from the bundled, offline
  ``ai_agent_offline_research_corpus_v2`` knowledge base. No network or API key required, so the
  whole lab runs deterministically without any provider credentials. This is the client used by
  default because it is what makes `make test` / the CLI reproducible offline.
- ``TavilySearchClient``: thin real-provider wrapper, used only when ``TAVILY_API_KEY`` is set.

Matching is a small TF-IDF-style ranking over each topic's title/tags/research-question text so
that generic words shared by nearly every topic (e.g. "agent", "multi") do not dominate the
match, while topic-distinguishing words do. Queries with no real overlap against any topic
(e.g. asking about a subject the corpus does not cover) deliberately return an empty list rather
than a low-confidence guess -- ResearcherAgent turns that into a visible error the Supervisor can
react to instead of silently citing irrelevant sources.
"""

from __future__ import annotations

import json
import logging
import math
import re
from abc import ABC, abstractmethod
from functools import lru_cache
from pathlib import Path
from typing import Any

from multi_agent_research_lab.core.config import Settings, get_settings
from multi_agent_research_lab.core.errors import AgentExecutionError, StudentTodoError
from multi_agent_research_lab.core.schemas import SourceDocument

logger = logging.getLogger(__name__)

_TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9']+")
_STOPWORDS = {
    "the",
    "a",
    "an",
    "and",
    "or",
    "for",
    "of",
    "to",
    "in",
    "on",
    "with",
    "vs",
    "is",
    "are",
    "be",
    "by",
    "at",
    "as",
    "into",
    "about",
    "write",
    "summary",
    "summarize",
    "research",
    "research question",
    "compare",
    "comparing",
    "report",
    "500",
    "word",
}
_MIN_MATCH_SCORE = 0.3
_MIN_OVERLAP_TOKENS = 2
"""Require at least 2 shared keywords, not just 1.

A single shared token is too easy to trigger by coincidence (e.g. the filler phrase
"state-of-the-art" contributing the isolated token "state", or a rare token like "LLM" that
happens to appear in exactly one unrelated topic's tags). Requiring 2+ overlapping tokens
turns those into honest "no confident match" results instead of confidently-wrong retrieval.
"""


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_PATTERN.findall(text) if tok.lower() not in _STOPWORDS]


class SearchClient(ABC):
    """Provider-agnostic search client contract."""

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        """Search for documents relevant to a query."""


class _TopicIndex:
    """Lightweight in-memory TF-IDF index over the offline corpus topic metadata."""

    def __init__(self, topics: list[dict[str, Any]]) -> None:
        self._topics = topics
        self._doc_tokens: list[set[str]] = []
        for topic in topics:
            meta = topic["topic"]
            text = " ".join(
                [
                    meta.get("name", ""),
                    " ".join(meta.get("tags", [])),
                    meta.get("research_question", ""),
                    meta.get("working_thesis_for_evaluation", ""),
                ]
            )
            self._doc_tokens.append(set(_tokenize(text)))

        n_docs = len(topics) or 1
        df: dict[str, int] = {}
        for tokens in self._doc_tokens:
            for tok in tokens:
                df[tok] = df.get(tok, 0) + 1
        self._idf = {tok: math.log(n_docs / count) + 1e-9 for tok, count in df.items()}

    def best_match(self, query: str) -> tuple[dict[str, Any] | None, float]:
        query_tokens = set(_tokenize(query))
        if not query_tokens or not self._topics:
            return None, 0.0

        best_topic: dict[str, Any] | None = None
        best_score = 0.0
        for topic, doc_tokens in zip(self._topics, self._doc_tokens, strict=True):
            overlap = query_tokens & doc_tokens
            if len(overlap) < _MIN_OVERLAP_TOKENS:
                continue
            score = sum(self._idf.get(tok, 0.0) for tok in overlap)
            # Normalize by query length so short and long queries are comparable.
            score /= math.sqrt(len(query_tokens))
            if score > best_score:
                best_score = score
                best_topic = topic
        return best_topic, best_score


@lru_cache(maxsize=4)
def _load_corpus(corpus_dir: str) -> _TopicIndex:
    root = Path(corpus_dir)
    topics_dir = root / "topics"
    manifest = root / "manifest.csv"
    if not topics_dir.is_dir():
        raise AgentExecutionError(f"Offline corpus not found at '{root}'. Check CORPUS_DIR.")

    filenames: list[str]
    if manifest.exists():
        import csv

        with manifest.open(encoding="utf-8") as fh:
            filenames = [row["filename"] for row in csv.DictReader(fh)]
    else:
        filenames = sorted(p.name for p in topics_dir.glob("*.json"))

    topics: list[dict[str, Any]] = []
    for name in filenames:
        path = topics_dir / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            topics.append(json.load(fh))

    if not topics:
        raise AgentExecutionError(f"Offline corpus at '{root}' contains no topic files.")

    logger.info("Loaded offline research corpus: %d topics from %s", len(topics), root)
    return _TopicIndex(topics)


def _truncate(text: str, limit: int = 320) -> str:
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return f"{cut}..."


def _topic_to_sources(topic: dict[str, Any], max_results: int) -> list[SourceDocument]:
    kb = topic["knowledge_base"]
    topic_id = topic["benchmark_metadata"]["topic_id"]
    docs: list[SourceDocument] = []

    for source in kb.get("source_documents", []):
        if len(docs) >= max_results:
            break
        docs.append(
            SourceDocument(
                title=source["title"],
                url=None if source.get("is_synthetic") else source.get("provenance_url"),
                snippet=_truncate(source.get("full_text", "")),
                metadata={
                    "citation_id": source["citation_label"],
                    "document_class": source.get("document_class"),
                    "is_synthetic": source.get("is_synthetic", False),
                    "topic_id": topic_id,
                },
            )
        )

    if len(docs) < max_results:
        for article in kb.get("knowledge_articles", []):
            if len(docs) >= max_results:
                break
            docs.append(
                SourceDocument(
                    title=article["title"],
                    url=None,
                    snippet=_truncate(article.get("content", "")),
                    metadata={
                        "citation_id": article["article_id"],
                        "document_class": "knowledge_article",
                        "is_synthetic": False,
                        "topic_id": topic_id,
                    },
                )
            )

    return docs[:max_results]


class OfflineCorpusSearchClient(SearchClient):
    """Retrieves sources from the bundled offline research corpus (no network required)."""

    def __init__(self, corpus_dir: str = "ai_agent_offline_research_corpus_v2") -> None:
        self._corpus_dir = corpus_dir

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        index = _load_corpus(self._corpus_dir)
        topic, score = index.best_match(query)
        if topic is None or score < _MIN_MATCH_SCORE:
            logger.warning(
                "No offline corpus topic matched query %r (best score=%.3f, min=%.3f)",
                query,
                score,
                _MIN_MATCH_SCORE,
            )
            return []

        topic_title = topic["topic"]["name"]
        logger.info("Matched query %r to corpus topic %r (score=%.3f)", query, topic_title, score)
        return _topic_to_sources(topic, max_results)


class TavilySearchClient(SearchClient):
    """Real web-search provider, used only when TAVILY_API_KEY is configured."""

    def __init__(self, api_key: str) -> None:
        self._api_key = api_key

    def search(self, query: str, max_results: int = 5) -> list[SourceDocument]:
        try:
            from tavily import TavilyClient
        except ImportError as exc:
            raise StudentTodoError(
                "TAVILY_API_KEY is set but the `tavily-python` package is not installed. "
                "Run `pip install tavily-python` or unset TAVILY_API_KEY to use the offline "
                "corpus search client instead."
            ) from exc

        client = TavilyClient(api_key=self._api_key)
        try:
            response = client.search(query=query, max_results=max_results)
        except Exception as exc:  # noqa: BLE001
            raise AgentExecutionError(f"Tavily search failed: {exc}") from exc

        return [
            SourceDocument(
                title=item.get("title", "Untitled"),
                url=item.get("url"),
                snippet=_truncate(item.get("content", "")),
                metadata={"provider": "tavily", "score": item.get("score")},
            )
            for item in response.get("results", [])[:max_results]
        ]


def get_search_client(settings: Settings | None = None) -> SearchClient:
    """Factory: real Tavily client when a key is configured, offline corpus otherwise."""

    settings = settings or get_settings()
    if settings.tavily_api_key:
        return TavilySearchClient(api_key=settings.tavily_api_key)
    return OfflineCorpusSearchClient(corpus_dir=settings.corpus_dir)
