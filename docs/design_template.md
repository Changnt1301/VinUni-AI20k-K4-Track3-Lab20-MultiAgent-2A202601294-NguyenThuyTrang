# Design Template

## Problem

Xây một research assistant nhận một câu hỏi nghiên cứu dài (`ResearchQuery.query`), tìm nguồn
liên quan, phân tích và tổng hợp thành một câu trả lời cuối (`final_answer`) có trích dẫn nguồn
rõ ràng — rồi so sánh chất lượng/latency/cost của cách làm đó với một baseline single-agent
(một lần gọi LLM, không tool). Ràng buộc thực tế của bài lab: không có `OPENAI_API_KEY`/
`TAVILY_API_KEY` mặc định, nên hệ thống phải chạy được **hoàn toàn offline, xác định
(deterministic)** bằng kho `ai_agent_offline_research_corpus_v2/` (30 topic JSON về multi-agent
systems) và một LLM client fallback không cần mạng, đồng thời vẫn "cắm" được provider thật
(OpenAI/Tavily) khi có key mà không đổi code agent.

## Why multi-agent?

Single-agent baseline (một lần gọi LLM, không search) không có bằng chứng nào để trích dẫn —
câu trả lời hoàn toàn dựa vào tri thức nội tại của model, không kiểm chứng được và
`citation_coverage` luôn bằng 0. Với một research task cần grounding vào nguồn cụ thể, việc tách
vai trò tạo ra hai lợi ích đo được:

1. **Researcher tách biệt khỏi Writer** → có một bước retrieval độc lập, sinh ra `sources` là
   dữ liệu thô, immutable, có provenance (`document_id`/`article_id`) — Writer/Critic sau đó
   *phải* trích dẫn về nguồn đó thay vì tự bịa.
2. **Critic (bonus) kiểm tra độc lập với Writer** → citation coverage và trích dẫn ngoài phạm vi
   (out-of-range) được audit bằng rule-based check, không phụ thuộc vào chính model đã viết ra
   câu trả lời (tránh "false consensus" — model tự chấm bài của chính nó).

Đánh đổi thật (không giấu): multi-agent tốn nhiều bước hơn → latency/token cao hơn baseline một
lượt gọi. Xem `reports/benchmark_report.md` để có số đo latency/cost/citation thật thay vì suy
đoán — đây chính là thứ multi-agent "mua" được bằng chi phí đó.

## Agent roles

| Agent | Responsibility | Input | Output | Failure mode |
|---|---|---|---|---|
| Supervisor | Chọn worker kế tiếp; enforce `max_iterations` + retry budget per stage | `ResearchState` hiện tại (route_history, các field đã có) | `state.route_history` + 1 route mới, `state.errors` nếu có guardrail kích hoạt | Route sai policy → vòng lặp vô ích cho tới khi hết `max_iterations` (đã test: `final_answer` present không bao giờ route lại về researcher — xem `test_final_answer_present_never_reroutes_to_researcher`) |
| Researcher | Tìm nguồn từ `SearchClient` (offline corpus mặc định, Tavily nếu có key), ghi `research_notes` | `request.query`, `request.max_sources` | `state.sources`, `state.research_notes` | Corpus không có topic khớp (query ngoài phạm vi 30 topic) → trả `[]`, ghi lỗi vào `state.errors`, **không** đoán bừa một topic không liên quan |
| Analyst | Tổng hợp `sources` thành `analysis_notes`, gắn cờ nguồn synthetic | `state.sources`, `state.research_notes` | `state.analysis_notes` | Không có `sources` → guard sớm, ghi lỗi, không gọi LLM vô ích |
| Writer | Viết `final_answer`: đoạn dẫn nhập (LLM) + "Key Findings" + "Sources" (tất định, không qua LLM) với marker `[n]` | `state.analysis_notes` (fallback `research_notes`), `state.sources` | `state.final_answer` (luôn có, kể cả khi không có bằng chứng — trả lời thẳng thắn "không đủ bằng chứng") | LLM provider lỗi lặp lại → sau `max_retries_per_step` lần, Supervisor tự viết fallback tất định (không qua LLM) để đảm bảo pipeline luôn kết thúc |
| Critic (bonus) | Audit `final_answer`: citation coverage, marker trích dẫn ngoài phạm vi | `state.final_answer`, `state.sources` | `state.critic_notes`, cảnh báo vào `state.errors` nếu coverage < 50% hoặc có marker sai | Không tự sửa `final_answer` — chỉ gắn cờ, tránh vòng lặp sửa-tự-đánh-giá vô hạn |

## Shared state

`ResearchState` (xem `src/multi_agent_research_lab/core/state.py`):

- `request: ResearchQuery` — input gốc, bất biến, mọi agent tham chiếu lại được audience/query gốc.
- `route_history: list[str]` + `iteration: int` — lịch sử điều phối; là nguồn duy nhất Supervisor
  dùng để tính retry-budget (đếm route lặp liên tiếp ở cuối `route_history`) và là nguồn duy nhất
  quyết định stop condition trong `graph/workflow.py` (`_route_after_supervisor`).
- `sources: list[SourceDocument]` — bằng chứng thô có provenance (`metadata.citation_id`,
  `is_synthetic`, `topic_id`); Writer/Critic đánh số theo *chỉ số trong list này*, nên list phải
  ổn định (không bị agent sau sắp xếp lại).
- `research_notes` / `analysis_notes` / `final_answer` / `critic_notes` — 4 tầng output, mỗi tầng
  là "hand-off artifact" độc lập thay vì một transcript hội thoại chung — theo đúng khuyến nghị
  trong corpus (`A02`: "separate evidence, hypotheses, decisions, actions").
- `agent_results: list[AgentResult]` — lịch sử đầy đủ (kể cả `metadata.cost_usd`/`tokens`) dùng
  cho benchmark (`evaluation/benchmark.py::estimate_cost_usd`).
- `errors: list[str]` — kênh guardrail duy nhất: mọi retry/fallback/audit warning đều ghi vào đây,
  không silent-fail ở đâu khác.
- `trace: list[dict]` — timeline sự kiện (route, done, failed, span duration) để export JSON qua
  `malab trace` và hiển thị trong report.

## Routing policy

```text
supervisor
  ├─ iteration >= max_iterations?              -> done (ghi lỗi "max_iterations reached")
  ├─ final_answer đã có?
  │     ├─ enable_critic & chưa chạy critic     -> critic
  │     └─ else                                 -> done
  ├─ sources rỗng?                              -> researcher
  │     (nếu đã thử researcher >= max_retries_per_step lần liên tiếp -> ép sang writer)
  ├─ analysis_notes rỗng?                       -> analyst
  │     (nếu đã thử analyst >= max_retries_per_step lần liên tiếp -> ép sang writer)
  └─ else                                       -> writer
        (nếu writer tự nó thất bại >= max_retries_per_step lần -> Supervisor viết fallback
         tất định trực tiếp, next = done — không còn nơi nào để "ép" tiếp)
```

Điểm thiết kế quan trọng: **kiểm tra `final_answer` trước tiên**, không phải `sources` trước
tiên. Nếu không, sau khi Writer đã tạo một câu trả lời degraded (do sources rỗng), vòng lặp kế
tiếp sẽ thấy `sources` vẫn rỗng và route ngược lại về `researcher` — ping-pong vô hạn. Có test
regression riêng cho lỗi này (`test_final_answer_present_never_reroutes_to_researcher`).

Cài đặt: `src/multi_agent_research_lab/agents/supervisor.py`. Graph hóa: `graph/workflow.py`
(LangGraph `StateGraph`, supervisor là hub, mọi worker quay lại supervisor).

## Guardrails

- **Max iterations**: `Settings.max_iterations` (mặc định 6, env `MAX_ITERATIONS`). Kiểm tra ở
  đầu `SupervisorAgent.run` — hard stop tuyệt đối, không phụ thuộc logic khác.
- **Timeout**: `Settings.timeout_seconds` (mặc định 60s) truyền vào `OpenAIChatLLMClient` làm
  timeout mỗi call (client offline không cần vì không gọi mạng).
- **Retry**: `Settings.max_retries_per_step` (mặc định 2) — đếm số lần một stage
  (researcher/analyst/writer) lặp liên tiếp ở cuối `route_history` trước khi Supervisor coi là
  "đã thử đủ, không thử nữa".
- **Fallback**: researcher/analyst hết retry budget → ép sang `writer` (viết câu trả lời
  degraded nhưng trung thực từ dữ liệu có sẵn); writer hết retry budget → Supervisor tự viết
  câu trả lời tất định (không qua LLM, không thể fail) rồi dừng — đảm bảo pipeline *luôn* kết
  thúc trong hữu hạn bước bất kể provider có sập hay không.
- **Validation**: mọi input qua Pydantic (`ResearchQuery`, `SourceDocument`, `AgentResult`,
  `BenchmarkMetrics`); `CriticAgent` audit `final_answer` sau khi sinh (citation coverage,
  marker `[n]` ngoài phạm vi `1..len(sources)`).

## Benchmark plan

3 query trong `configs/lab_default.yaml::benchmark.queries`, chạy qua cả `single_agent` và
`multi_agent`, đo bằng `malab benchmark`:

| Query | Kỳ vọng | Vì sao |
|---|---|---|
| "Compare single-agent and multi-agent workflows for customer support" | Multi-agent: sources > 0, citation_coverage cao; single-agent: citation_coverage = 0 | Khớp topic 1 trong corpus offline (điểm TF-IDF cao, xem `services/search_client.py`) |
| "Research GraphRAG state-of-the-art and write a 500-word summary" | Multi-agent: **degraded path** — `sources = []`, `errors` chứa "exceeded retry budget", nhưng vẫn có `final_answer` (không crash, không hallucinate nguồn) | GraphRAG không nằm trong 30 topic của corpus — minh hoạ chủ đích cho failure mode + guardrail (xem phần failure mode trong `reports/benchmark_report.md`) |
| "Summarize production guardrails for LLM agents" | Multi-agent: **degraded path** tương tự — index chỉ match theo title/tags nên chủ đề tồn tại trong corpus (topic 26) nhưng không match được vì từ khoá "guardrails" không nằm trong title | Giới hạn thật của retrieval theo keyword-title, ghi nhận công khai thay vì che giấu |

Metric đo mỗi run (`evaluation/benchmark.py`): `latency_seconds` (wall-clock), `estimated_cost_usd`
(tổng `cost_usd` các agent ghi lại — bằng 0 khi chạy offline), `quality_score` (proxy tự động
0-10, **không thay thế** peer review theo `docs/peer_review_rubric.md`), `citation_coverage`
(% sources có marker `[n]` hợp lệ trong `final_answer`), `failure_rate` (tỷ lệ run không có
`final_answer`). Kết quả thật: xem `reports/benchmark_report.md`.
