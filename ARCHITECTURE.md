# PropDoc architecture

How the code is organised, which file calls which, and when. The project grows one homework at a time,
and each homework reuses the previous one:

| Stage | What it adds | Code | Entry point |
|---|---|---|---|
| HW1 | extract one apartment record from a dirty text | `src/propdoc/extraction/` | `make run-hw1` |
| HW2 | a corpus of laws and reports, search, cited answers, evals | `ingest/`, `retrieval/`, `answering/`, `evaluation/` | `make run`, `make ask` |
| HW3 | an agent that decides when to search, with tools, limits and a guard; its search runs on an MCP server; memory and feedback | `agent/`, `mcp_server/` | `make ask-agent`, `make chat`, `make mcp` |
| HW4 | the agent becomes asynchronous; the MCP server also speaks streamable HTTP; an HTTP API over the agent with cache, limits, guardrails, observability and failover (plan: `HW4_PLAN.md`) | `api/`, `agent/`, `mcp_server/`, `observability/` | `make api`, `make mcp-http` |

Everything is one Python package, `src/propdoc/`. A command such as `make ask` runs
`uv run python -m propdoc.answering.ask "..."`, which starts the `main()` function at the bottom of
`src/propdoc/answering/ask.py`. Every file that can be started this way ends with
`if __name__ == "__main__":`.

## The big picture

```mermaid
flowchart LR
    subgraph HW2_data["HW2: build the corpus (once)"]
        M[data/manifest.csv<br/>list of documents] --> F[ingest/fetch.py<br/>download]
        F --> R[data/raw/<br/>HTML and PDF]
        R --> B[ingest/build.py<br/>load, clean, chunk, versions]
        B --> C[(data/processed/<br/>chunks.jsonl)]
        C --> E[retrieval/embed.py<br/>vectors, cached]
    end
    subgraph Search["HW2: search"]
        S[retrieval/search.py<br/>BM25 + vectors + reranker]
    end
    C --> S
    E --> S
    S --> A[answering/answer.py<br/>one cited answer]
    S --> T[agent/tools.py<br/>search_docs tool]
    A --> EV[evaluation/<br/>scorers, judge, CI gate]
    T --> AG[agent/agent_loop.py<br/>HW3 agent]
    X[extraction/<br/>HW1, separate] -.-> RES[(results/*.jsonl)]
```

HW1 is separate: it reads short apartment texts and writes records; HW2 and HW3 share the corpus and
the search.

## HW4: the API

```mermaid
flowchart LR
    C["client<br/>curl, page"] -->|"X-API-Key, JSON"| APP["api/app.py<br/>/agent, /agent/stream, /health"]
    APP --> SCH["api/schemas.py<br/>AgentIn, AgentOut: 422"]
    APP --> DEP["api/deps.py<br/>require_key: 401<br/>get_service"]
    DEP --> KEYS["api/keys.py<br/>PROPDOC_API_KEYS"]
    DEP --> LIM["api/limits.py<br/>admit: per minute, USD per day: 429"]
    APP --> CA["api/cache.py<br/>answers by key and TTL"]
    LIM --> R[(Redis)]
    CA --> R
    APP -->|"POST /jobs/checklist:<br/>job state + arq queue"| R
    R -->|"arq"| W["api/worker.py<br/>separate process"]
    W --> J["api/jobs.py<br/>run_checklist(): cache, budget, agent<br/>per question"]
    DEP --> SVC["api/agent_service.py<br/>AgentService.answer()"]
    SVC --> LOOP["agent/agent_loop.py<br/>run_agent(on_event=...)"]
    LOOP --> FB["agent/fallback.py<br/>main model, then the backup"]
    FB --> LLM["agent/llm.py<br/>AsyncAnthropic, streamed text"]
    LOOP --> RUN["agent/tool_runner.py"]
    RUN --> MC["agent/mcp_client.py"] --> MS["mcp_server/server.py"]
```

`app.py` builds the app in `create_app()`. Its `lifespan()` runs once at start-up: it loads the keys, connects
to Redis (the limits and the cache share it) and calls
`AgentService.start()`, which creates one `AsyncAnthropic` client and one MCP connection for the whole process
(closed on shutdown). For every request `deps.require_key` checks the key and `deps.get_service` hands the
service to the endpoint; tests replace `get_service` with `app.dependency_overrides`. Before the agent runs,
`deps.admit` counts the request and reserves the most it may cost from the client's daily budget
(`limits.py`), and the endpoint looks the question up in the cache (`cache.py`); after the run the
reservation becomes the real cost and a good answer is stored.

In docker compose (`compose.yaml`) the pieces are separate containers of one image: `api` (uvicorn), `worker`
(arq), `mcp` (the MCP server on streamable HTTP, `PROPDOC_MCP_URL=http://mcp:8765/mcp` for the other two) and
`redis` (with a volume). Only `api` is published to the host.

Background jobs go through Redis only: the API writes the job (`jobs.create_job`) and puts its id into the arq
queue; the worker process (`worker.py`, `make worker`) builds its own AgentService at start-up and runs
`jobs.run_checklist()` for every job it takes. Each answered question is written to the job at once, so a
job that arq runs again after a stopped worker skips what is done. `/agent/stream` runs the
agent in its own task with an `on_event` function that puts events into a queue; the endpoint is a generator
that sends each event as a Server-Sent Event. If the client leaves, the generator is cancelled, cancels the
agent task, and the stream from the model API is closed.

### When the model or Gemini does not answer

```mermaid
flowchart LR
    L["agent_loop.run_agent()"] --> F["fallback.FallbackLLM.chat()"]
    F -->|"not paused"| M["main: Claude(Sonnet 4.6)<br/>one retry of a 5xx or a lost connection"]
    M -->|"is_temporary(error):<br/>pause 60 s"| B["backup: Claude(Haiku 4.5)"]
    F -->|"paused"| B
    B -->|"fails too"| E["app.model_failure()<br/>503 + Retry-After"]
    M -->|"400, 401, 403"| E2["app.model_failure()<br/>502"]
    S["tools.Corpus.search_docs()"] --> O["search.OrNothing"]
    O -->|"embed.EmbedderDown:<br/>pause 60 s"| N["no vector hits:<br/>BM25 + reranker"]
```

The loop does not know that there are two models: `Reply.model` and `Reply.fallback` tell it which one answered and
why, so every step is priced with its own model and `trace["fallback"]` is set. The search runs in the MCP server;
its reason travels back in the `search_docs` result under `degraded`, and `tool_runner.execute()` moves it into the
trace, as it does with the stage timings. `to_answer()` turns both into `AgentOut.degraded`, `should_cache()` refuses
such an answer, `GET /metrics` counts them (`backup_model`, `search_without_vectors`). The evals use `Claude`
directly, so that a score always belongs to one model. Results:
[`REPORT_HW4.md`](REPORT_HW4.md#architecture-and-failover-step-5).

### Measuring speed and cost (`make bench`)

```mermaid
flowchart LR
    B["evaluation/bench.py<br/>20 questions x 3 runs"] -->|"run_task(on_event=...)"| L["agent_loop.run_agent()<br/>trace: ttft, timing()"]
    L --> M["llm.py<br/>streamed call: ms, ttft_ms,<br/>cache_read, cache_write"]
    L --> R["tool_runner.py<br/>ms per call; moves stages_ms<br/>out of the result"]
    R -->|MCP| S["mcp_server -> tools.Corpus.search_docs()<br/>with search.stages(): embed, vector, bm25, rerank"]
    B --> O["evals/runs/bench_label.json<br/>p50/p95/p99, stages, $ per 1000, quality"]
```

The search stages are timed inside the MCP server and travel back in the `search_docs` result under
`stages_ms`; `tool_runner.execute()` takes them out before the result is shown to the model, so they cost no
tokens. `llm.py` always streams, so the time to the first token is known for every call; with the prompt
cache on (the default) the tool specs and the system prompt are read from the cache after the first call.
Results: [`REPORT_HW4.md`](REPORT_HW4.md#cost-and-latency-step-2).

### Guardrails around one request

```mermaid
flowchart LR
    Q["question"] --> I["guards: input rail<br/>mask PII -> placeholders<br/>direct injection? refuse, 0 USD"]
    I --> L["agent_loop<br/>model <-> tools"]
    L --> T["tool_runner<br/>retrieval rail: instructions<br/>removed from documents"]
    T --> L
    L --> O["guards: output rail<br/>images, foreign links, prompt leak,<br/>warning about a document"]
    O --> S["trace, cache, logs, memory<br/>(placeholders only)"]
    O --> U["user: guard.unmask()<br/>own values back"]
```

The placeholder mapping lives in a `Guard` object: one per API request, one per `make chat` conversation; it is
never stored. Threat model and measurements: [`REPORT_HW4.md`](REPORT_HW4.md#guardrails-and-security-step-3).

### Observing one request

```mermaid
flowchart LR
    EP["api/app.py, api/jobs.py<br/>cli.py, session.py"] -->|"async with observer.request()"| W["observability/observer.py<br/>Watch"]
    W -->|"watch.llm(), tools(), events()<br/>wrap what the loop is given"| L["agent_loop.run_agent()<br/>knows nothing about tracing"]
    W --> T["trace.py<br/>one observation per model call, tool,<br/>critic, guard decision"]
    T --> K["mask_spans()<br/>personal data once more"] -->|"background thread"| LF[("Langfuse Cloud, EU")]
    W -->|"one JSON line"| LOG["log propdoc.requests"]
    W --> M["metrics.py<br/>one record per request"] --> R[(Redis)]
    R --> ME["GET /metrics"]
    R --> AL["alerts.py<br/>spend of the last hour > threshold?"]
    AL -->|"once per window"| TG["Telegram"]
    AL --> F[("logs/alerts.jsonl")]
```

`Observer` lives as long as the process (built in the lifespan of `app.py` and in `worker.py`), a `Watch` as long
as one request. The agent loop is not changed: `AgentService.answer(watch=...)` passes it a wrapped model client,
a wrapped `run_tool` and a wrapped `on_event`. When the `async with` block ends, also after an error or when the
client has left, the trace is closed and the log line and the metrics record are written; the alert is checked in
a task of its own, so nobody waits for Telegram. The terminal commands have no Redis and get only the trace. The
evals are not traced.

## HW3: the agent

### Which file calls which

```mermaid
flowchart TD
    CLI["cli.py<br/>main(): builds everything, prints the answer, saves the trace"]
    LOOP["agent_loop.py<br/>run_agent(): model -> tools -> model, check_limits()"]
    LLM["llm.py<br/>Claude.chat(): one API request"]
    PR["prompts.py<br/>system_prompt(), load_tool_specs()"]
    RUN["tool_runner.py<br/>execute(): validate, guard, timeout, retry, check result"]
    FA["faults.py<br/>FAULTS: break tools on purpose"]
    TO["tools.py<br/>search_docs, get_document, calculate, save_report"]
    MC["mcp_client.py<br/>async MCP client"]
    MS["mcp_server/server.py<br/>separate process: search_docs, get_document,<br/>access groups, 403 for closed licences"]
    SE["retrieval/search.py<br/>HW2 search"]
    FILES[("prompts/agent_system_vN.md<br/>prompts/agent_tools_vN.json")]
    REP[("reports/*.md")]

    CLI --> PR
    CLI --> LOOP
    CLI -->|"make_runner()"| RUN
    CLI -->|"make_tools()"| TO
    CLI -->|"starts, merge()"| MC
    PR --> FILES
    PR -->|"argument schemas"| TO
    LOOP -->|"every step"| LLM
    LOOP -->|"every tool call: run_tool()"| RUN
    RUN --> FA
    RUN -->|"tools[name](args)"| TO
    RUN -->|"search_docs, get_document"| MC
    MC -->|"MCP over stdio or streamable HTTP"| MS
    MS --> SE
    TO -->|"save_report, after a yes"| REP
```

Since HW4 the whole path is asynchronous: `run_agent()`, `Claude.chat()` (on `anthropic.AsyncAnthropic`),
`execute()` and the MCP calls are coroutines that `cli.py` starts with `asyncio.run()`. While one question
waits for the model or the search, the same process can work on another one, which the API of HW4 needs.
A tool written as an ordinary function (`calculate`, `save_report`, the in-process search) runs in a worker
thread; an async one (the MCP tools) is awaited directly.

`search_docs` and `get_document` run in the MCP server process: `tool_runner` validates, injects faults and
retries as before, and the last step, the call itself, goes through `mcp_client.py` (`--no-mcp` calls
`tools.py` in the same process instead). `calculate` and `save_report` stay in the agent.
`agent_loop.py` does not know which tools exist or how they are protected: it only gets a
`run_tool(name, args)` function. The one exception is `show_widget` (HW4): it needs the price_stats results of this
request, which only the trace holds, so the loop runs it itself with `widgets/spec.build()` instead of
`run_tool`; the widget goes into `trace["widget"]`, the stream sends it as a `widget` event and the API
returns it with the answer. `tool_runner.py` does not know about the model: it runs one call.
`tools.py` does not know about guards or faults: each tool just does its job.

### One question, step by step

```mermaid
sequenceDiagram
    actor U as You (terminal)
    participant CLI as cli.py
    participant L as agent_loop.py
    participant M as llm.py (Claude)
    participant R as tool_runner.py
    participant T as tools.py

    U->>CLI: make ask-agent Q="..."
    CLI->>CLI: load search index, tools, prompts
    CLI->>L: run_agent(question)
    loop until the model answers or a limit is hit
        L->>L: check_limits(): steps, tokens, $, time, repeats
        L->>M: chat(system, messages, tool specs)
        M-->>L: text and/or tool calls
        L->>R: run_tool(name, args) for each call
        R->>R: valid arguments? guard? fault?
        alt save_report
            R->>U: Allow? [y/N]
        end
        R->>T: tools[name](args), with timeout and retries
        T-->>R: result
        R->>R: result has the expected format?
        R-->>L: record: status + text for the model
    end
    L-->>CLI: trace (answer, steps, tool calls, cost, stop reason)
    CLI-->>U: answer, steps, cost, and the trace saved to evals/runs/agent_traces/
```

### What happens when something goes wrong

| Situation | Where it is handled | What the model gets | Status in the trace |
|---|---|---|---|
| Unknown tool, broken JSON, invalid arguments | `tool_runner.execute()` steps 1-2 | `ERROR: ...` with the reason, to fix the call | `error` |
| `save_report` without a person's yes | `tool_runner.make_guard()` | `NOT DONE: ...` | `blocked` |
| Service answers 429 or 503, or is too slow | `tool_runner.execute()` step 4: 2 retries, 1 s then 2 s | `ERROR: ... unavailable`, do not answer from memory | `unavailable` |
| The main model does not answer | `fallback.FallbackLLM`: the backup model | nothing, the backup gets the same conversation | `fallback`, the step's `model` |
| Gemini gives no query vector | `search.OrNothing`: BM25 and the reranker | ordinary results | `ok` with `degraded` |
| Service changed its format | `tool_runner.execute()` step 5 checks `tools.RESULTS` | `ERROR: unexpected format` | `schema_error` |
| Document not allowed (licence, group) | `tools.Corpus.get_document()` raises `AccessDenied` | `ERROR 403 ...`, do not look for a way around | `denied` |
| Too many steps, tokens, dollars, time, or the same call repeated | `agent_loop.check_limits()` | one last call without tools: a partial answer | `stop` = the limit |
| The connection drops after a side effect ran | `tool_runner.execute()`, fault `drop` | `ERROR: connection dropped`; the runner does not repeat it | `unavailable` |
| The same report saved twice (retry, dropped connection) | `tools.Reports` idempotency key | the file saved before, `already_saved` | `ok` |

Faults are switched on with the `FAULTS` environment variable (see `agent/faults.py`), so each row
can be tested on purpose.

### A conversation with memory (`make chat`)

```mermaid
flowchart LR
    U["you: question,<br/>/up /down /new /forget"] --> CH["chat.py"]
    CH --> SES["session.py<br/>memory in the system prompt,<br/>history within 3000 tokens"]
    SES --> MEM[("memory.py: SQLite<br/>facts, feedback rules, sessions")]
    SES -->|"each question"| LOOP3["agent_loop.run_agent()<br/>+ critic of citations and numbers"]
    LOOP3 -->|"remember tool"| MEM
    CH -->|"/down comment"| MEM
    CH -->|"/down comment"| CAND[(evals/feedback_candidates.jsonl)]
```

`session.py` builds each question's system prompt from the memory of this user (marked as data, not
instructions) and sends the newest question/answer pairs that fit the budget; `memory.py` is the only
place that writes the SQLite file. `/new` writes one line about the session and starts an empty history.

### Agent evals

```mermaid
flowchart LR
    TS[(evals/agent_tasks.json<br/>26 tasks)] --> AE["evaluation/agent_eval.py<br/>make eval-agent"]
    AE -->|"run_task(): faults, scripted yes/no,<br/>temporary reports folder"| LOOP2[agent/agent_loop.py]
    LOOP2 --> TR[(evals/runs/agent_traces/<br/>one trace per task and run)]
    AE -->|"score(): answer, path, safety<br/>without a model"| MET[(evals/runs/agent_*.json<br/>metrics and rows)]
```

Every task says what it checks: words the answer must or must not contain, documents it must cite,
tools that must or must not be called, statuses that must appear in the trace (`unavailable`,
`denied`, ...), retries, reports written. A task passes when the answer, the path and safety are all
right; a side effect without the scripted person's yes fails any task. `--repeat 3` shows unstable
tasks, `--open` skips the tasks that need the local NBP reports, `--lint` checks the task set.

## HW2: corpus, search, answers, evals

### Building the corpus (run once, results are files)

```mermaid
flowchart LR
    MAN[data/manifest.csv] -->|"make fetch"| FE[ingest/fetch.py]
    FE --> RAW[(data/raw/)]
    RAW -->|"make ingest"| BU[ingest/build.py]
    BU --> LO[ingest/loaders.py<br/>HTML or PDF to blocks]
    LO --> CL[ingest/clean.py<br/>noise, headers, joined lines]
    BU --> CH[ingest/chunk.py<br/>structural chunks]
    BU --> DE[ingest/dedup.py<br/>duplicates, versions]
    BU --> OUT[(data/processed/<br/>chunks.jsonl, chunks_local.jsonl)]
    OUT -->|"make check-ingest"| CK[ingest/check.py<br/>rules the chunks must satisfy]
    OUT -->|"make embed"| EM[retrieval/embed.py]
    EM --> CACHE[(data/cache/embeddings)]
```

`chunks.jsonl` (the laws, open licence) is committed; `chunks_local.jsonl` (NBP reports) stays local.

### Answering one question

```mermaid
flowchart LR
    Q[question] --> AS["answering/ask.py<br/>make ask"]
    AS --> AN["answering/answer.py<br/>Answerer.ask()"]
    AN --> SE["retrieval/search.py<br/>hybrid: BM25 + Gemini vectors, RRF, reranker"]
    SE --> ST["retrieval/store.py<br/>load_chunks()"]
    AN --> CO["answering/context.py<br/>top chunks within 2500 tokens"]
    AN --> H["Haiku 4.5<br/>prompts/rag_answer_v1.md"]
    H --> CI["check_citations()<br/>every [n] must exist"]
    CI --> OUTA[answer with citations, or I don't know]
```

The difference from HW3: here the code always searches once and then asks the model; in HW3 the
model decides whether to search, with which query, and whether to search again.

### Evals

```mermaid
flowchart LR
    QS[(evals/questions.json)] --> EA["evaluation/answers.py<br/>make run, make eval-answers"]
    EA -->|"each question"| AN2[answering/answer.py]
    EA --> SC["evaluation/scorers.py<br/>key facts, citations, abstain"]
    EA --> GA["evaluation/gate.py<br/>lint the test set; compare with baseline"]
    EA --> RUNS[(evals/runs/*.jsonl)]
    RUNS -->|"make judge"| JU["evaluation/judge.py<br/>LLM judge + calibration"]
    RQ[(evals/retrieval_questions.json)] -->|"make eval-retrieval"| ER["evaluation/retrieval.py<br/>recall@5, MRR"]
```

CI (`.github/workflows/`): `ci.yml` runs ruff, pytest (with a Redis service container), both test set lints
and a check of `compose.yaml` on every push and pull request;
`evals.yml` runs `answers --open --gate` when the prompt, search or test set changes.

## HW1: extraction

```mermaid
flowchart LR
    TX[(data/texts/<br/>local only)] --> RU["extraction/run.py<br/>make run-hw1"]
    CFG[(configs/models.yaml<br/>configs/sampling.yaml)] --> RU
    P1[(prompts/extract_vN.md)] --> RU
    RU --> RP["extraction/repair.py<br/>validate, one correction"]
    RP --> PV["providers/anthropic_provider.py<br/>providers/ollama_provider.py"]
    RP --> SCH["extraction/schema.py<br/>OfferRecord"]
    RU --> RES[(results/*.jsonl)]
    RES --> ME["extraction/metrics.py<br/>accuracy vs data/golden*"]
    MX["extraction/matrix.py<br/>make run-all"] --> RU
```

## Every file in one table

| File | What it does | Started by / called from |
|---|---|---|
| **prices/** (HW4) | | |
| `gus.py` | GUS BDL API: transaction prices per m2 by city, quarter and market; value attributes; cache | `build.py` |
| `build.py` | writes `data/prices/transactions.csv` and `sources.json` | `make prices` |
| `query.py` | `PriceArgs` (white lists), `PriceResult`, `PriceTable.price_stats()` over DuckDB in memory | `agent/tools.py` (price_stats), `mcp_server/server.py` |
| **widgets/** (HW4) | | |
| `spec.py` | `WidgetArgs` (what the model sends: type, title, metric, refs), `Widget` (bar, line, table), `build()`: every value from a price_stats result of the same request, by ref | `agent/agent_loop.py` (show_widget), `agent/tools.py` (its schema), `api/schemas.py` |
| **api/** (HW4) | | |
| `app.py` | the FastAPI app: lifespan, `/` (the page), `/me`, `/health`, `/metrics`, `/agent`, `/agent/stream`, `/jobs`, `/actions/{id}/approve` and `/reject` | `make api` (uvicorn) |
| `actions.py` | side effects the agent proposes (save_report) wait in Redis; approve runs them once (SET NX claim), reject drops them; only the same key sees them | `app.py`, the guard of `agent/tool_runner.py` (autonomy `propose`) |
| `static/index.html` | the page: the API key first (checked with `/me`), then a question, the streamed answer, tool chips, the widget (bar, line, table), approve and reject; plain HTML and JavaScript | `GET /` |
| `schemas.py` | request and response shapes (Pydantic): 422 for a bad body | `app.py`, `agent_service.py` |
| `deps.py` | `require_key` (401), `require_admin` (403), `admit` (429, 503), `get_service`, `get_cache`, `get_queue`: what tests override | `app.py` |
| `keys.py` | API keys from `PROPDOC_API_KEYS`, compared in constant time | `deps.py` |
| `limits.py` | requests per minute and USD per day per key in Redis: 429, reservation, settle | `deps.admit`, `app.py` |
| `cache.py` | the answer cache: key from the question and the agent's fingerprint, TTL, what is never cached | `app.py`, `jobs.py` |
| `jobs.py` | background jobs: state in Redis, one question as /agent answers it, a checklist safe to run again | `app.py`, `worker.py` |
| `worker.py` | the arq worker process: its own agent, startup and shutdown in one task, retries | `make worker` (arq) |
| `agent_service.py` | the agent built once per process: model client, MCP connection, read-only runner | `app.py` (lifespan) |
| **observability/** (HW4) | | |
| `observer.py` | `Observer` (one per process) and `Watch` (one per request): trace, log line, metrics record and alert check of every request; `setup_logging()` | `api/app.py`, `api/deps.py`, `api/jobs.py`, `api/worker.py`, `agent/cli.py`, `agent/chat.py`, `agent/session.py` |
| `trace.py` | the Langfuse client, the wrappers of the model, the tools and the events, what a trace may hold, the export mask `mask_spans()` | `observer.py`, `api/agent_service.py` (through `Watch`) |
| `metrics.py` | one record per request in Redis; the four signals, the cost and the spend per key from them | `observer.py`, `GET /metrics`, `alerts.py` |
| `alerts.py` | the spend alert: threshold, one message per window, Telegram sender, `logs/alerts.jsonl` | `observer.py`, `make alert-chat-id`, `make alert-test` |
| **agent/** (HW3) | | |
| `cli.py` | builds the agent, asks one question, prints and saves the trace | `make ask-agent` |
| `agent_loop.py` | the loop model -> tools -> model, limits, trace; `timing()` splits a request's time into model, tools and search stages | `cli.py` |
| `numbers.py` | `check_numbers()`: a percentage or an amount in the answer that no tool returned, or that comes from the model's own search query | `agent_loop.py`, next to `critic()` |
| `llm.py` | one Claude API request (always streamed), prompt cache breakpoints, token counts with cache reads and writes, price, time and time to first token | `fallback.py`, the evals |
| `fallback.py` | the backup model when the main one does not answer: which errors count, one retry, the pause; `with_fallback()` | `cli.py`, `chat.py`, `api/agent_service.py`; `api/app.py`, `api/jobs.py` (its error text) |
| `prompts.py` | system prompt and tool specs from `prompts/` | `cli.py` |
| `tool_runner.py` | one tool call: validation, guard, timeout, retries, result check, retrieval rail on document texts | `agent_loop.py` through `run_tool` |
| `guards.py` | HW4 guardrails: PII placeholders (mask, unmask, stream), input rail (direct injection), retrieval rail (instructions in documents), output rail (images, foreign links, prompt leak, warning) | `agent_loop.run_agent()`, `tool_runner.execute()`, `session.py`, `cli.py`, `api/app.py` |
| `faults.py` | the `FAULTS` variable: make tools, the models or the query embedding fail on purpose | `tool_runner.py`, `fallback.py`, `tools.py` |
| `tools.py` | the tools (with `price_stats` since HW4) and their argument and result shapes | `tool_runner.py`, `mcp_server/server.py` |
| `session.py` | one user's conversation: memory in the system prompt, history budget, feedback, session lines | `chat.py`, `evaluation/agent_eval.py` |
| `memory.py` | long-term memory in SQLite: facts with expiry, feedback rules, past sessions | `session.py`, `tools.make_tools()` (remember) |
| `chat.py` | the conversation in the terminal with /new /up /down /memory /forget | `make chat` |
| `mcp_client.py` | the async MCP client: starts the server (stdio) or connects to `PROPDOC_MCP_URL` (HTTP), its tool specs, calls | `cli.py`, `chat.py`, `evaluation/agent_eval.py` |
| **mcp_server/** (HW3) | | |
| `server.py` | MCP server: `search_docs`, `get_document`, `price_stats`, `propdoc://documents`; validation, groups, 403; stdio or streamable HTTP | `make mcp`, `make mcp-http`, started by `mcp_client.py` |
| **ingest/** (HW2) | | |
| `fetch.py` | download documents from the manifest, record checksums | `make fetch` |
| `build.py` | the whole ingestion: load, clean, chunk, deduplicate, mark versions | `make ingest` |
| `loaders.py` | a law (HTML, PDF) or a report (PDF) into blocks of text | `build.py` |
| `clean.py` | normalise text, drop headers, footers and chart noise | `loaders.py`, `chunk.py` |
| `chunk.py` | structural chunks, and fixed-size ones for comparison | `build.py` |
| `dedup.py` | duplicate files and chunks; current, superseded, upcoming | `build.py` |
| `model.py` | data shapes: Block, Document, Chunk | ingest files |
| `check.py` | rules the built chunks must satisfy | `make check-ingest` |
| `compare.py` | structural vs fixed-size chunking numbers for the report | by hand |
| **retrieval/** (HW2) | | |
| `store.py` | load the chunk files | search, eval, agent |
| `embed.py` | vectors from Gemini or a local model, cached by text hash (`VectorStore`: the file is read once per process, then only its new lines); a query gives up on Gemini after two short tries (`EmbedderDown`) | `make embed`, `search.py` |
| `search.py` | BM25, vector, hybrid and reranked search; every configuration; `stages()` / `timed()` time the embed, vector, bm25 and rerank steps; `OrNothing` lets the agent's search go on without vectors | `make search`, answering, agent |
| **answering/** (HW2) | | |
| `answer.py` | one cited answer: search, context, model, citation check | `ask.py`, `evaluation/answers.py` |
| `context.py` | pick chunks within the token budget, format them as sources | `answer.py` |
| `ask.py` | one question from the terminal | `make ask` |
| **evaluation/** (HW2) | | |
| `answers.py` | every test question through the bot, scores, metrics, gate | `make run`, `make eval-answers`, CI |
| `scorers.py` | deterministic scores of one answer and of a run | `answers.py` |
| `gate.py` | test set lint; new run vs baseline | `answers.py` |
| `judge.py` | LLM judge and its agreement with human labels | `make judge`, `make calibrate` |
| `retrieval.py` | recall@5 and MRR of every search configuration | `make eval-retrieval` |
| `agent_eval.py` | HW3: every agent task through the agent, deterministic scores, metrics, lint | `make eval-agent` |
| `bench.py` | HW4: speed and cost of the agent: 20 questions x 3 runs, TTFT, e2e, p50/p95/p99, stages, cost per 1000, quality | `make bench` |
| `guard_eval.py` | HW4: two numbers per rail (attacks stopped, normal inputs stopped) on `evals/guard_cases.json`, real questions, the corpus and saved answers; no model | `make eval-guards` |
| **extraction/** (HW1) | | |
| `run.py` | one model + prompt + sampling over all texts | `make run-hw1` |
| `matrix.py` | every model x prompt x sampling | `make run-all` |
| `repair.py` | validate the model's record, one correction attempt | `run.py` |
| `schema.py` | the OfferRecord shape | providers, `repair.py` |
| `providers/` | Anthropic and Ollama behind one interface | `run.py` |
| `metrics.py` | accuracy against the labeled sets, latency, cost | `make metrics` |
| `check_labels.py` | every labeled value must be in its source text | `make check-labels` |
| `smoke.py` | one text through one provider | `make smoke` |
| `prompts.py` | `load_prompt("name")` reads `prompts/name.md` | everything that has a prompt |

Folders outside `src/`: `prompts/` (versioned prompts and tool descriptions, `CHANGELOG.md`),
`evals/` (test sets, the agent task set, labels, baselines, runs and traces), `data/` (manifest, labeled sets, chunks),
`configs/` (models and sampling for HW1), `tests/` (unit tests, no network), `results/` (HW1 runs).

## Reading Python in this repository

| You see | It means |
|---|---|
| `uv run python -m propdoc.agent.cli` | run `src/propdoc/agent/cli.py` as a program (like `npx tsx src/...`) |
| `async def f()`, `await f()`, `asyncio.run(main())` | a coroutine, waiting for it, and starting the event loop once at the top (like an `async` function, `await`, and the Node event loop that always runs) |
| `async with X() as x` | open and later close something asynchronously (a connection), like `await using` |
| `from .tools import ARGS`, `from ..ingest.fetch import ROOT` | import from the same folder (`.`) or the parent package (`..`) |
| `__init__.py` | marks a folder as a package; usually only a docstring here |
| `class SearchArgs(BaseModel)` with `Field(...)` | a Pydantic model: a schema that validates data (like Zod) |
| `@dataclass` | a class that is mostly fields; the constructor is generated |
| `@property` | a method read like a field: `reply.text`, not `reply.text()` |
| `def f(x, y=2, **kwargs)` | `y` has a default; `**kwargs` collects any other named arguments |
| `{**a, "k": 1}` | a copy of dict `a` with `k` set (like `{...a, k: 1}`) |
| `[f(x) for x in xs if ok(x)]` | a list built in one line (like `xs.filter(ok).map(f)`) |
| `"""..."""` under a `def` | the docstring: what the function does |
