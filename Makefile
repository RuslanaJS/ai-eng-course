.PHONY: setup prices run-hw2 ask-agent eval-agent bench eval-guards alert-chat-id alert-test mcp mcp-http api worker chat run run-hw1 run-all smoke metrics check-labels test lint clean clean-results fetch ingest check-ingest embed eval-retrieval search ask eval-answers check-testset eval-gate judge calibrate

# Like `npm install`: creates .venv and installs dependencies from pyproject.toml
setup:
	uv sync

# HW3: the agent on its task set over the MCP server, the tasks the committed corpus can answer (28 of 31), one run,
# then the metrics. About 10 minutes and 1.5 USD with Sonnet 4.6 (needs ANTHROPIC_API_KEY and GEMINI_API_KEY).
run: setup
	uv run python -m propdoc.evaluation.agent_eval --open

# HW4: the price table data/prices/transactions.csv from the GUS BDL API (GUS_BDL_KEY in .env raises the limits);
# the API answers are cached in data/raw/prices/, ARGS=--refresh asks again
prices: setup
	uv run python -m propdoc.prices.build $(ARGS)

# HW2: the RAG bot on the test questions that the committed corpus (the laws) can answer, then the metrics.
# About 3 minutes and 0.1 USD the first time (needs ANTHROPIC_API_KEY and GEMINI_API_KEY).
run-hw2: setup
	uv run python -m propdoc.evaluation.answers --open

# HW1: extract all texts with Haiku (prompt v2, T=0), validate, save to results/, print metrics.
# About 2 minutes and 0.2 USD; needs the local data/texts/.
run-hw1: setup
	uv run python -m propdoc.extraction.run
	uv run python -m propdoc.extraction.metrics

# Every model x prompt version x sampling, skipping configurations that already have results.
# The local Ollama runs take about 15-20 minutes each.
run-all: setup
	uv run python -m propdoc.extraction.matrix
	uv run python -m propdoc.extraction.metrics --set dev
	uv run python -m propdoc.extraction.metrics --set test

# One text through Anthropic (needs a key in .env): make smoke ID=005
smoke: setup
	uv run python -m propdoc.extraction.smoke $(ID)

# Every labeled value must be findable in its source text
check-labels: setup
	uv run python -m propdoc.extraction.check_labels

# HW2: download the open-licence corpus documents and record their provenance (data/fetch_log.jsonl).
# Preview first: make fetch ARGS=--dry-run
fetch: setup
	uv run python scripts/fetch_corpus.py $(ARGS)

# HW2: turn the downloaded documents into chunks (data/processed/chunks.jsonl), about 3 minutes
ingest: setup
	uv run python -m propdoc.ingest.build $(ARGS)

# Rules the real chunks must satisfy (headers, noise, sizes, versions); run after make ingest
check-ingest: setup
	uv run python -m propdoc.ingest.check

# HW2 step 2: embed all chunks with the local model and with Gemini (cached by text hash, a re-run costs nothing)
embed: setup
	uv run python -m propdoc.retrieval.embed $(ARGS)

# recall@5 and MRR of every search configuration on evals/retrieval_questions.json
eval-retrieval: setup
	uv run python -m propdoc.evaluation.retrieval $(ARGS)

# One query through a search configuration: make search Q="Czy cudzoziemiec potrzebuje zezwolenia?"
search: setup
	uv run python -m propdoc.retrieval.search "$(Q)" $(ARGS)

# A cited answer: make ask Q="Czy cudzoziemiec potrzebuje zezwolenia na zakup mieszkania?" (needs ANTHROPIC_API_KEY)
ask: setup
	uv run python -m propdoc.answering.ask "$(Q)" $(ARGS)

# Every test question through the bot, three times, scored without a model (about 0.3 USD)
eval-answers: setup
	uv run python -m propdoc.evaluation.answers --repeat 3 $(ARGS)

# CI layer without keys: the test set has no mechanical errors
check-testset: setup
	uv run python -m propdoc.evaluation.answers --lint

# What CI runs with keys: laws only, compared with evals/baseline_open.json (about 0.1 USD)
eval-gate: setup
	uv run python -m propdoc.evaluation.answers --open --gate

# LLM judge on the last full run, and its agreement with the human labels
judge: setup
	uv run python -m propdoc.evaluation.judge evals/runs/answers_rag_answer_v1.jsonl

calibrate: setup
	uv run python -m propdoc.evaluation.judge --calibrate evals/labels.json

# HW3: one question to the agent, it asks you before saving a report (needs ANTHROPIC_API_KEY and GEMINI_API_KEY)
# make ask-agent Q="Czy obywatel Ukrainy potrzebuje zezwolenia na zakup mieszkania?"   FAULTS=503@search_docs to break a tool
ask-agent: setup
	uv run python -m propdoc.agent.cli "$(Q)" $(ARGS)

# HW3: a conversation with memory and feedback (/new /up /down <comment> /memory /forget /quit)
chat: setup
	uv run python -m propdoc.agent.chat $(ARGS)

# HW3: the PropDoc MCP server on stdio, for an MCP client such as Claude Desktop (the agent starts its own).
# PROPDOC_GROUPS=public sets the client's access groups. Logs go to stderr; stdout is the protocol.
mcp: setup
	uv run python -m propdoc.mcp_server.server

# HW4: the same server on streamable HTTP, http://127.0.0.1:8765/mcp, shared by many clients.
# Point the agent at it: PROPDOC_MCP_URL=http://127.0.0.1:8765/mcp make ask-agent Q="..."
mcp-http: setup
	uv run python -m propdoc.mcp_server.server --transport http

# HW4: the API on http://127.0.0.1:8000 (documentation on /docs). Needs PROPDOC_API_KEYS, ANTHROPIC_API_KEY and
# GEMINI_API_KEY in .env; it starts its own MCP server unless PROPDOC_MCP_URL points to a running one.
api: setup
	uv run uvicorn propdoc.api.app:app --port 8000

# HW4: the worker that answers background jobs (POST /jobs/checklist) from the arq queue in Redis
worker: setup
	uv run arq propdoc.api.worker.WorkerSettings

# HW3: every task of evals/agent_tasks.json through the agent, scored without a model (about 0.3 USD).
# ARGS="--repeat 3" for stability, "--open" for the committed corpus only, "--lint" to check the task set
eval-agent: setup
	uv run python -m propdoc.evaluation.agent_eval $(ARGS)

# HW4: speed and cost of the agent, 20 questions x 3 runs (about 4 USD with Sonnet 4.6).
# ARGS="--list" shows the questions without model calls, "--label before", "--compare" shows all runs
bench: setup
	uv run python -m propdoc.evaluation.bench $(ARGS)

# HW4: the guardrails (agent/guards.py) on attacks and on normal questions, the corpus and saved answers:
# two numbers per rail, written to evals/runs/guards.json. No model calls, 0 USD
eval-guards: setup
	uv run python -m propdoc.evaluation.guard_eval

# HW4: set up the Telegram spend alert: the ids of the chats that wrote to the bot (for TELEGRAM_CHAT_ID in .env),
# then a test message. No model calls
alert-chat-id: setup
	uv run python -m propdoc.observability.alerts --chat-id

alert-test: setup
	uv run python -m propdoc.observability.alerts --test

test: setup
	uv run pytest

lint: setup
	uv run ruff check src tests

# Caches only: results/ is a committed snapshot, remove it with `make clean-results`
clean:
	rm -rf .pytest_cache .ruff_cache

clean-results:
	rm -f results/*.jsonl

# Metrics for all full runs in results/ vs the golden set
metrics: setup
	uv run python -m propdoc.extraction.metrics
