# PropDoc HW1: structured extraction

Extracts one apartment record from dirty Polish real-estate texts and compares Anthropic Haiku 4.5
with a local qwen2.5:3b (Ollama). Part of the AI Engineering course project, see `PROJECT_PLAN.md`
(the plan is mirrored from a planning document) and `README.md` / `REPORT_HW1.md`. HW2 (RAG with evals,
`REPORT_HW2.md`) lives in the same package; its plan is `HW2_PLAN.md`.

## Commands

- `make test` unit tests (no network), `make lint` ruff.
- `make run` HW3: the agent on the 28 tasks the committed corpus can answer, over MCP, one run, then metrics (about 1.5 USD with Sonnet 4.6, needs `ANTHROPIC_API_KEY` and `GEMINI_API_KEY`). `make run-hw2` is the HW2 RAG bot on the open-corpus questions (about 0.1 USD).
- `make ask-agent Q="..."` HW3: one question to the agent (`FAULTS=503@search_docs` breaks a tool on purpose); its search runs on the MCP server (`make mcp` starts it alone). `make eval-agent` scores the task set. How the files fit together: `ARCHITECTURE.md`.
- `make api` and `make worker` HW4: the agent over HTTP and its background jobs (need Redis and `PROPDOC_API_KEYS`), or everything with `docker compose up --build`. `make bench` speed and cost (about 2 USD), `make eval-guards` the guardrails (free). `FAULTS=503@llm` breaks the main model on purpose.
- `make run-hw1` Haiku, prompt v2, T=0 on all texts, then metrics (about 0.2 USD, needs `ANTHROPIC_API_KEY` in `.env`).
- `make run-all` every model x prompt x sampling, skips configurations that already have results.
- `make metrics` dev-set table, `uv run python -m propdoc.extraction.metrics --set test|--report`.
- `make check-labels` every labeled value must be findable in its source text.

## Rules of the repo

- **Language.** Everything in the repo (code, comments, docstrings, error strings, prompts, changelog, docs) is English. Exceptions in Ukrainian: the project plan `PROJECT_PLAN.md`, the homework plans `HWn_PLAN.md` and the slides `docs/propdoc-slides.pdf`. Chat with the user is Ukrainian; the gitignored `WORKING_NOTES.md` may be Ukrainian.
- **A record is one apartment.** Area, rooms and floor are single numbers; price per m2 is a `{min, max}` range of the whole development (the apartment's own price is hidden on the source site); there is no total price and no building-level field. `floor` is stored as written in the source (`Parter` = 0, `1 piętro` = 1), nothing is converted.
- **Do not invent.** A field that the text does not state is `null` (`not_stated` for enums). Never derive a price by multiplication.
- **Two labeled sets.** `data/golden` (dev) is used to find errors and write prompt rules; `data/golden_test` (held-out) is only for measuring. Do not tune on the test set; if you did look at it, say so in `prompts/CHANGELOG.md`.
- **Prompts are append-only.** A new version is a new file `prompts/extract_vN.md`; results and the changelog refer to version names.
- **Models.** Extraction (HW1) and the RAG answer (HW2): Haiku 4.5 (`claude-haiku-4-5`). The HW3 agent: Sonnet 4.6 (`claude-sonnet-4-6`, chosen on 2026-11-29 by full eval runs; Haiku runs need `--max-usd 0.05`). Not the 5.5 models: they reject non-default temperature. The SDK has no `temperature` argument, it goes through `extra_body`.
- **Source texts stay local.** `data/texts/` is gitignored because the terms of the source pages forbid redistribution. Do not commit them and do not re-download them by script; tests that read them skip when the folder is empty.
- **Never commit** `.env`, `.claude/settings.local.json` or `WORKING_NOTES.md`. `results/*.jsonl` is a committed snapshot behind `REPORT_HW1.md`.
- **Git.** Work in a branch and merge it into `main` fast-forward only (`git merge --ff-only`, no merge commits); working branches may be pushed to the remote (as a backup); after the merge into `main`, delete the branch on the remote. Keep commits logical. Moving a tag or force-pushing needs the user's explicit OK and a backup tag first.

## Skills (`.claude/skills/`)

- `run-experiment` how to run, rerun and compare configurations safely.
- `prompt-iteration` how to improve a prompt without overfitting to the test set.
- `release-check` what to verify before tagging, submitting or posting the link.
