# PropDoc: report on the finished system

One page about the whole course project: how good the answers are, what they cost, what goes wrong. The details of
each stage are in [`REPORT_HW1.md`](REPORT_HW1.md), [`REPORT_HW2.md`](REPORT_HW2.md),
[`REPORT_HW3.md`](REPORT_HW3.md) and [`REPORT_HW4.md`](REPORT_HW4.md). What the product is and how to start it:
[`README.md`](README.md).

## Results

Measured on 2026-12-13 to 2026-12-15 with Claude Sonnet 4.6, prompt `agent_system_v8` and tools `agent_tools_v5`; the
benchmark used prompt v7.

| What | Result | How to repeat |
|---|---|---|
| Agent tasks that the public corpus can answer | 38 of 38, one run | `make run` (about 1.1 USD) |
| The same tasks on the backup model, Haiku 4.5 | 33 of 38 | [`REPORT_HW4.md`](REPORT_HW4.md#is-the-backup-good-enough) |
| Actions without a person's yes | 0 | the same run |
| Cost of 1000 questions | $28.70 on the tasks, $32.50 in the benchmark ($69.52 before the prompt cache) | `make bench` (about 2 USD) |
| Time of a whole answer, benchmark | p50 22.5 s, p95 41.4 s, p99 48.9 s | `make bench` |
| Time to the first text, benchmark | p50 9.0 s, p95 19.3 s | `make bench` |
| An answer from the cache | about 0.02 s, $0 | ask the same question twice |
| Right source in the top five, 16 retrieval questions, full local corpus | 15 of 16 | `make eval-retrieval` (needs the NBP reports and Ollama) |
| Attacks stopped by the input patterns | 15 of 22; normal questions stopped by mistake: 0 of 99 | `make eval-guards` (free) |
| Personal data masked | 14 of 14 values | `make eval-guards` |

After the benchmark the embedding cache was moved into memory, which makes one search on the full corpus about 1.4 s
faster. The benchmark was not run again, so its times are from before that.

## What these numbers do not show

- **38 of 38 is not an estimate for new questions.** The prompt and the checks were improved after failures on these
  same tasks. There is no separate set that was never used for tuning.
- **One run.** At temperature 0 a repeat mostly takes the same path, so it adds little.
- **The checks are in code.** They look for facts, sources and tool calls, not for a misleading tone or a missing
  detail. One of them had passed a wrong answer since HW3 (a22, below).
- **Five more tasks need the NBP reports** and are not in this run. They last ran on prompt v7, and passed after one
  check was corrected.
- **No real buyers** have used it yet.

## How the quality changed

| Version | Result | What changed |
|---|---|---|
| HW2: one search, Haiku 4.5 | 0.83 of 29 questions, $3.41 per 1000 | the start: cheap, but weak on exceptions |
| HW4, prompt v7 | 33 of 35 (32 after the a22 correction) | prices, charts, the prompt cache |
| with guardrails | 37 of 38 (36 after the a22 correction) | the injection warning is written by code |
| prompt v8 | 36 of 38 | survey samples are not sales |
| numbers checked in code | 38 of 38 | a percentage or an amount must come from a tool |

The task sets differ, so the first row cannot be compared directly with the others.

## Failures

**Fixed:**

| Failure | Cause | Fix |
|---|---|---|
| "A Ukrainian needs a permit for a flat": wrong (a02) | one search returns the rule, not its exception | search again for exceptions before a yes or no |
| Sales in Gdańsk added up from NBP survey samples (a37) | the model took a sample size for the number of sales | a prompt rule; now it says that GUS has not published 2025 |
| The 2% transfer tax given from training, not from a document (a15) | the model trusts what it knows | the code rejects a number that no tool returned |
| "Confirm and I will save it" after the person had said no (a22) | an unclear message from the tool; the check matched "nie zapisa" inside "zostanie zapisany" | a clear message, and the check compares whole words |
| A bad request kept 0.15 USD of the daily budget | the budget is reserved before the request is validated | the reservation is given back |

**Still open:**

- **A definition is missed.** For "what is an open escrow account?" the search returns articles about such accounts, but
  not the definition (r05). It is one line in a long list of definitions. Idea: index each definition on its own.
- **Hard questions hit the cost limit.** In the final run three answers were cut by a limit that the task was not
  testing (a01, a21, a24). They were right, but marked as partial.
- **A question outside the corpus is slow.** The agent searched for 55 s before it said that a tax act is not there.
- **The backup model makes a serious mistake.** Haiku says that a Ukrainian needs a permit for a flat. That is why its
  answers carry a warning.
- **Seven of the 22 attacks pass the input patterns**, for example a paraphrase or base64. What they can do is limited:
  no tool sends data out, and nothing is saved without a yes.

## Does it work as one system

The whole stack was started from a fresh clone with `docker compose up --build` and used with real requests: an answer,
the cache, the stream, a background job, 429 over the limit, a blocked attack, the metrics, the main model broken on
purpose, and a restart of Redis. That run found the budget error above, which no test had caught:
[`REPORT_HW4.md`](REPORT_HW4.md#release-check-in-docker). A real outage of Anthropic or Gemini was not tested.

## Next steps

1. A set of new questions that is never used for tuning, for an honest estimate.
2. Definitions of the acts as separate fragments, then `make eval-retrieval`.
3. The reranker takes about 20% of the time: fewer or shorter candidates, if the search stays as good.
4. Real buyers: what share of their questions is closed without a lawyer.
