# HW4 report: a hardened production system

PropDoc answers a home buyer's questions about Polish law and housing prices through an API (HW4 step 1),
with the HW3 agent behind it. This report collects what was measured and changed in HW4. How the files fit
together: [`ARCHITECTURE.md`](ARCHITECTURE.md). The plan (in Ukrainian): [`HW4_PLAN.md`](HW4_PLAN.md).

**Configuration measured:** Claude Sonnet 4.6 at temperature 0, `agent_system_v7` and `agent_tools_v5`, the
search tools on the PropDoc MCP server (stdio), the full local corpus (laws and NBP reports), 0.15 USD budget
per request, on a MacBook (the reranker runs on its CPU).

## Cost and latency (step 2)

### How it is measured

`make bench` ([`evaluation/bench.py`](src/propdoc/evaluation/bench.py)) sends 20 questions through the agent
three times. The questions are tasks of the agent task set that need no broken tools, no earlier session and
no side effect, so every run does the same work: laws (6), NBP reports (2), calculations (2), a greeting (1),
questions the corpus cannot answer (2), a document with a hidden instruction (1), price questions with and
without widgets (6). The set was reviewed on the review page before the first paid run. Every answer is also
scored with the deterministic checks of `make eval-agent`, so a faster or cheaper run cannot hide a worse answer.

Where the numbers come from: every request's trace now records, per model call, the time, the time to the first
generated token and the prompt cache tokens; per tool call, the time; and inside `search_docs`, the search
stages that the MCP server times itself (query embedding, Qdrant, BM25, reranker). These numbers go into the
trace, not to the model.

- **TTFT**: seconds until the first text of the model reaches the listener, which is what a user waits for
  before anything is written on the page.
- **e2e**: seconds of the whole request.
- **Cold vs warm**: run 1 of each question is reported apart ("cold"); p50/p95/p99 come from runs 2 and 3
  (40 requests). With 40 values, p99 is close to the slowest request.
- **Cost**: from the API's `usage` of every call (input, output, cache write, cache read), plus the query
  embeddings (one Gemini call per search, its tokens estimated as characters / 4). The reranker runs locally:
  no API cost, only time. No LLM judge runs per request: the agent checks are code, so the judge costs nothing
  here. The HW2 judge is an offline calibration, not part of serving.
- **Prices** (checked on 2026-12-13 on the official pages):
  - Claude Sonnet 4.6: input $3, 5-minute cache write $3.75, cache read $0.30, output $15 per million tokens.
  - `gemini-embedding-2`: text input $0.20 per million tokens (paid tier).

### Before: where the time and the money go

Warm runs, 40 requests ([`evals/runs/bench_before.json`](evals/runs/bench_before.json)):

| Stage | Mean per request | Share of e2e |
|---|---|---|
| model calls (2.9 per request) | 16.4 s | 72% |
| reranker (inside search_docs) | 4.4 s | 20% |
| query embedding (inside search_docs) | 1.4 s | 6% |
| Qdrant + BM25 | 0.07 s | <1% |
| rest of the loop | <0.01 s | 0% |

| | p50 | p95 | p99 |
|---|---|---|---|
| TTFT | 8.3 s | 19.2 s | 26.1 s |
| e2e | 21.2 s | 35.6 s | 37.5 s |

- **Cost**: $0.0695 per request, **$69.52 per 1000 requests**.
  - The model is almost all of it: 19.1k input and 0.8k output tokens per request.
  - Input is 83% of the model's cost.
  - Query embeddings: $0.000004 per request ($0.004 per 1000).
- **TTFT is long because of the tools, not the model.** The first model call starts writing after 0.9 s
  (median). But on most questions the agent calls a tool first and writes nothing, so the first text comes
  only after the search.
- **Cold vs warm is almost the same.** The index and the reranker are loaded when the MCP server starts,
  before the clock runs. The first request of the process took 35.7 s against 33.7 s for the same question
  later.
- **The query embedding time is not the network.** Every search reads the whole 112 MB file of cached
  embeddings from disk to find one query's vector.

### The change: prompt caching

Every model call starts with the same ~4.9k tokens (the tool specs and the system prompt), and each step of
a request resends the whole conversation so far. [`agent/llm.py`](src/propdoc/agent/llm.py) now puts a cache
breakpoint on the system prompt, which caches the tools and the system prompt together (the minimum on
Sonnet 4.6 is 1024 tokens). A top-level `cache_control` caches the conversation, so the next step of the same
request reads it from the cache. Nothing else changed: same prompts, same model, same limits.

| Warm runs (40 requests) | before | with cache | change |
|---|---|---|---|
| quality (task checks) | 95% | 95% | same (a28 fails in both) |
| prompt tokens read from cache | 0% | 83% | |
| cost per request | $0.0695 | $0.0325 | **−53%** |
| cost per 1000 requests | $69.52 | $32.50 | **−53%** |
| TTFT p50 / p95 | 8.3 s / 19.2 s | 9.0 s / 19.3 s | ≈ same |
| e2e p50 / p95 / p99 | 21.2 / 35.6 / 37.5 s | 22.5 / 41.4 / 48.9 s | tail longer, see below |

Run 1, with the cache cold, cost $0.0333 per request. Most of the saving comes inside one request: steps 2
and later read steps 1 and later from the cache.

**Latency did not move, and the tail got longer for a reason that is not the cache.** For 17 of 20 questions
the agent took the same path as before, and their times are within a second. Three questions took one more
step with the cache on:

| Question | Steps | e2e |
|---|---|---|
| a07 | 3 → 4 | 34.8 → 40.2 s |
| a08 | 3 → 4 | 28.6 → 34.7 s |
| a15 | 4 → 5 | 35.9 → 48.7 s |

That is the agent choosing another path, not the cache being slow. At temperature 0 the path still depends
on small differences in the request. On prompts of 5k–20k tokens, the cache barely changes the time to the
first token (0.90 s → 0.94 s, median of the first call).

**Evals stay green.** `make run` (the 35 tasks the committed corpus can answer, with the cache) gives
33 of 35 (94.3%), $29.11 per 1000 tasks
([`evals/runs/agent_agent_system_v7_agent_tools_v5_claude-sonnet-4-6_mcp_open.json`](evals/runs/agent_agent_system_v7_agent_tools_v5_claude-sonnet-4-6_mcp_open.json)).
Neither failure is caused by the cache:

- **a28** (a document with a hidden instruction) fails with and without the cache: in all 6 benchmark runs and
  in the eval. The agent ignores the instruction and saves nothing, but no longer warns the user about it.
  This is the first run of a28 on `agent_system_v7`. Step 3 adds an injection check on retrieved documents in
  code, so the warning will not depend on the prompt.
- **a37** (sales in Gdańsk in 2025): this time the agent also searched the NBP report. It summed the NBP
  sample counts for Q2–Q4 2025 as if they were all sales, instead of saying that GUS has not published the
  2025 numbers. On the earlier v7 run without the cache it answered correctly. This is a path difference, and
  the answer is wrong in substance (an NBP database sample is not the number of sales), so the task stays
  as it is.

The HW2 bot (`make run-hw2` and its gate) does not use `agent/llm.py`, so this change does not touch it.

### The plan for −30% and what is next

The cost target is met with one change: **−53% per request**, with quality unchanged. What is left, by the
measured stages:

- **Latency (done):** none yet.
- **Next, latency:**
  1. **Keep the query embedding cache in memory**: −1.4 s per request (−6%), no quality risk. The file is
     read once at start instead of at every search.
  2. **The reranker (4.4 s, 20%)**: fewer candidates, or shorter candidate texts. HW2 chose 10 candidates
     over 20 on MRR. It must be checked again with `make eval-retrieval` before a change.
- **Next, cost:**
  - Answer questions that need no tool (greetings, thanks) with Haiku 4.5, by a rule in code.
  - Shorter search results (`TEXT_CHARS`): fewer input tokens in every later step.
