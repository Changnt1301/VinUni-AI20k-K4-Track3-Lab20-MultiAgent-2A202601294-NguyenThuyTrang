from multi_agent_research_lab.services.llm_client import OfflineHeuristicLLMClient


def test_offline_client_is_deterministic_and_zero_cost() -> None:
    client = OfflineHeuristicLLMClient()
    r1 = client.complete("You are an analyst.", "RAG reduces hallucination. Fine-tuning is fast.")
    r2 = client.complete("You are an analyst.", "RAG reduces hallucination. Fine-tuning is fast.")
    assert r1.content == r2.content
    assert r1.cost_usd == 0.0


def test_offline_client_never_invents_text_outside_the_prompt() -> None:
    client = OfflineHeuristicLLMClient()
    context = "Sentence one is about apples. Sentence two is about oranges."
    response = client.complete("You are a writer.", context)
    # Every word in the (non-lead-in) output must trace back to the supplied context.
    body = response.content.split("\n\n", 1)[-1]
    assert body.strip() in context or all(
        word in context for word in body.split() if word.isalpha()
    )


def test_offline_client_handles_empty_prompt_without_crashing() -> None:
    client = OfflineHeuristicLLMClient()
    response = client.complete("You are an analyst.", "")
    assert isinstance(response.content, str)
