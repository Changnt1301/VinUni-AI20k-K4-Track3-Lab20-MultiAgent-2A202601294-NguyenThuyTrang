# Benchmark Report

| Run | Latency (s) | Cost (USD) | Quality | Citation cov. | Failure rate | Notes | Trace |
|---|---:|---:|---:|---:|---:|---|---|
| single_agent | 0.00 | 0.0000 | 5.0 | 0% | 0% | aggregated over 3 queries | [trace](reports/trace_single_agent_20260820T165438Z.json) |
| multi_agent | 0.07 | 0.0000 | 5.3 | 33% | 0% | aggregated over 3 queries | [trace](reports/trace_multi_agent_20260820T165438Z.json) |

## Analysis

- Highest quality proxy score: **multi_agent** (5.3/10).
- Fastest: **single_agent** (0.00s).
- Cheapest (measured): **single_agent** ($0.0000).
- Best citation coverage: **multi_agent** (33%).
- Multi-agent vs single-agent latency delta: +0.07s (81.4x).
- Multi-agent vs single-agent citation coverage delta: +33%.
