from multi_agent_research_lab.services.search_client import OfflineCorpusSearchClient


def test_matches_topic_for_on_corpus_query() -> None:
    client = OfflineCorpusSearchClient()
    docs = client.search("Explain multi-agent systems", max_results=3)
    assert docs
    assert len(docs) <= 3
    assert all(doc.title and doc.snippet for doc in docs)


def test_returns_empty_for_off_corpus_query() -> None:
    """Query about a topic the corpus does not cover at all should not guess a topic."""

    client = OfflineCorpusSearchClient()
    docs = client.search("Research GraphRAG state-of-the-art and write a 500-word summary")
    assert docs == []


def test_source_documents_flag_synthetic_material() -> None:
    client = OfflineCorpusSearchClient()
    docs = client.search("Compare single-agent and multi-agent workflows", max_results=9)
    assert any(doc.metadata.get("is_synthetic") for doc in docs)
    # Synthetic sources must never carry a real provenance URL.
    assert all(doc.url is None for doc in docs if doc.metadata.get("is_synthetic"))
