# Failure Mode Analysis

Deliverable #4 ("một đoạn giải thích failure mode và cách fix"). Numbers below are from the real
run that produced [`benchmark_report.md`](benchmark_report.md) and its two trace files
(`trace_single_agent_*.json`, `trace_multi_agent_*.json`) — nothing here is hypothetical.

## The failure mode: retrieval miss on an out-of-corpus query

`configs/lab_default.yaml` includes the query *"Research GraphRAG state-of-the-art and write a
500-word summary"*. GraphRAG is not one of the 30 topics in
`ai_agent_offline_research_corpus_v2/` (which covers multi-agent-systems topics: orchestration,
memory, guardrails, evaluation, etc. — not RAG architectures specifically). Running it through
`malab multi-agent` produces this trace:

```text
Route history: researcher -> researcher -> writer -> critic -> done

Errors / guardrail events:
- researcher: no offline sources matched query 'Research GraphRAG state-of-the-art and write a 500-word summary'
- researcher: no offline sources matched query 'Research GraphRAG state-of-the-art and write a 500-word summary'
- supervisor: 'researcher' exceeded retry budget (2/2); degrading to writer
```

**Naive failure mode this guards against:** without a retry cap, a supervisor whose routing rule
is simply "no `sources` yet → run researcher" would call `ResearcherAgent` forever — the offline
corpus search is deterministic, so a second, third, or hundredth attempt on the same query
returns the exact same empty result. That is an infinite loop, not a transient hiccup a retry
could fix. A more dangerous variant of the same root cause: if `WriterAgent` were allowed to
answer from the model's own background knowledge instead of only from `state.sources`, it would
silently produce an *uncited, unverifiable* answer about GraphRAG dressed up as if it came from
the offline corpus — a textbook case of the "cascading hallucination" and "false consensus"
failure modes documented in the corpus itself (`ai_agent_offline_research_corpus_v2/topics/13_*`,
`fact_bank` entries K006/K022).

## The fix (already implemented, not just planned)

Two independent guardrails, both in [`agents/supervisor.py`](../src/multi_agent_research_lab/agents/supervisor.py):

1. **Retry budget per stage** (`Settings.max_retries_per_step`, default 2): the supervisor counts
   how many times a stage repeats at the *tail* of `route_history`. On the 2nd consecutive
   `researcher` attempt with `sources` still empty, it stops retrying and forces the route to
   `writer`, logging why (`supervisor: 'researcher' exceeded retry budget (2/2); degrading to
   writer`) — the reason is visible in `state.errors`, not swallowed.
2. **Grounding is structural, not a prompt instruction**: `WriterAgent`
   ([`agents/writer.py`](../src/multi_agent_research_lab/agents/writer.py)) branches on
   `state.sources` being empty *before* calling the LLM. When empty, it uses a dedicated
   no-evidence prompt and never appends a "Key Findings"/"Sources" section (there is nothing to
   cite), so it cannot accidentally look grounded when it isn't — this was itself a bug caught
   and fixed during this run (see below), not merely a code-review assumption.
3. **Hard ceiling**: `Settings.max_iterations` (default 6) still applies as a last-resort cap
   regardless of the above, so even a bug in the retry-budget logic cannot produce an unbounded
   run.

Result for this query: `final_answer` is set to an honest "no sources were retrieved, no
substantive answer can be produced" note, `route_history` terminates normally
(`researcher, researcher, writer, critic, done` — 5 steps, well under the 6-iteration cap), and
`CriticAgent` correctly does not flag this as a citation-coverage problem (there was nothing to
cite in the first place — see the `if state.sources:` guard in `agents/critic.py`).

## A second, related failure mode found during this same run

The query *"Summarize production guardrails for LLM agents"* also fails to retrieve, even though
topic 26 (*"Least Privilege, Sandboxing, and Action Authorization"*) is substantively about
exactly this subject. The retrieval index
([`services/search_client.py`](../src/multi_agent_research_lab/services/search_client.py))
only scores a topic's **title + tags + research question**, not its full body — and the literal
word "guardrails" never appears in topic 26's title metadata. This is an honest limitation of
title-only indexing (a cheap, fast, in-memory TF-IDF match), not a bug: the alternative (matching
against full article bodies) would need to load and score ~2.8 MB of JSON per query, which is a
reasonable trade to revisit if this lab's corpus grows. It is called out here, and in
[`docs/design_template.md`](../docs/design_template.md#benchmark-plan), instead of being hidden —
the system correctly refuses to guess rather than mis-citing an unrelated topic (see
`test_search_client.py::test_returns_empty_for_off_corpus_query` and the `_MIN_OVERLAP_TOKENS`
comment in `search_client.py` for the earlier, worse behavior this replaced: a single shared word
like "state" from the filler phrase "state-of-the-art", or "LLM" appearing in one unrelated
topic's tags, used to be enough to confidently mis-route to the wrong topic).

## What the benchmark numbers say about the trade-off

| Run | Latency | Cost | Quality (proxy) | Citation coverage | Failure rate |
|---|---:|---:|---:|---:|---:|
| single_agent | 0.00s | $0 | 5.0/10 | 0% | 0% |
| multi_agent | 0.07s | $0 | 5.3/10 | 33% | 0% |

(`$0` cost on both runs because no `OPENAI_API_KEY` is configured in this environment — both use
`OfflineHeuristicLLMClient`, see [`docs/design_template.md`](../docs/design_template.md); with a
real key, `estimated_cost_usd` would reflect actual OpenAI token cost via
`OpenAIChatLLMClient`.) `failure_rate` is 0% for *both* runs by design: even the two
retrieval-miss queries above still produce a `final_answer`, so neither counts as a hard failure
— that is exactly the guardrail working as intended rather than the corpus coverage being
complete. The citation-coverage column is the more honest signal here: single-agent is
structurally incapable of citing anything (it never sees `state.sources`), while multi-agent hits
100% citation coverage on the one query the corpus actually covers well and drags the 3-query
average down to 33% on the two it doesn't — which is the multi-agent pipeline being transparent
about what it does and does not know, rather than papering over the gap.

## Exit ticket (`docs/lab_guide.md`)

**1. Case nào nên dùng multi-agent? Vì sao?** Khi task tách được thành các sub-task cần *loại
bằng chứng hoặc bước kiểm chứng khác nhau* — ví dụ run "customer support" ở trên: Researcher lấy
bằng chứng thô có provenance, Analyst tổng hợp/so sánh, Critic audit độc lập citation. Ở đây
multi-agent thắng rõ: citation coverage 100% so với 0% của single-agent, vì kiến trúc *buộc* phải
đi qua bước retrieval trước khi viết — single-agent không có cơ chế nào ép nó làm vậy. Cái giá
phải trả (81x latency so với baseline, dù cả hai đều dưới 100ms ở đây) là chấp nhận được khi câu
trả lời cần trích dẫn kiểm chứng được, không chỉ "nghe hợp lý".

**2. Case nào không nên dùng multi-agent? Vì sao?** Khi task không có bằng chứng nào để tách vai
trò retrieval/analysis/verification ra — 2/3 query benchmark ở trên (GraphRAG, guardrails) chứng
minh chính xác điều này: không có `sources` nào để Researcher lấy, nên Analyst/Critic chỉ chạy
theo quán tính (không việc gì thực sự để làm), và toàn bộ 4-5 bước chỉ để tạo ra cùng một câu trả
lời "không đủ bằng chứng" mà một single-agent baseline cũng nói được ngay lập tức, rẻ hơn. Dấu
hiệu thực nghiệm nhận biết: nếu `state.sources` liên tục rỗng và Supervisor liên tục phải dùng
retry-budget/fallback path, đó là tín hiệu cho thấy nên đơn giản hoá kiến trúc (hoặc mở rộng
corpus/nguồn dữ liệu) thay vì thêm agent.
