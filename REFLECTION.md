# Reflection: building PropDoc with a coding agent

Most of the code of HW1-HW3 was written by Claude Code; I set the goals, made the decisions, reviewed and
corrected. I am a Node.js developer and was learning Python on the way, so a large part of my work was making the
code readable enough to review it at all. That the whole course is in Python was a real minus for me: in Node.js I
would have understood the code much faster and more deeply, and the result would have been of more practical use
in my own work.

Checking the answers was not easy either. The documents, the test questions and most of the agent's answers are
in Polish, which I do not yet know well, so judging the quality of an answer took me time. Some of my review
decisions look like simply agreeing with the model; in fact I accepted its version only after reading the Polish
text more carefully myself.

Six episodes, mostly from HW3, each with what I asked, what the agent did well, what had to be rewritten and why.

## 1. Data we were not allowed to publish (HW1 and HW2)

**Asked.** In HW1: about 30 "dirty" texts of real apartment offers to extract records from.

**Done well.** The agent collected 29 apartment pages from rynekpierwotny.pl with a script, quickly, and kept a
manifest with the URL and the date of every text, so it was always clear where each one came from.

**Rewritten.** Nobody had checked whether we were allowed to use the pages that way, and the texts were committed
to a public repository. Before the HW2 submission we read the site's terms: they forbid scraping, using bots or AI
to copy or analyse the content and building databases from it. I decided not to ask the publisher for consent and
to use open data only. The texts were removed from the whole git history: the agent first rehearsed the rewrite in
a throwaway clone and made a full backup, and pushed the rewritten history only with my explicit OK (the rebuilt
commit is `d341d88`); the tests that need the texts now skip without them (`777df86`). For the HW2 corpus every
source got a licence status in the manifest: the laws come through the official ELI API (legal acts are not
protected by copyright), the NBP reports may be used with attribution but not republished, and the Tabelaofert
reports forbid redistribution, so only the laws are committed as chunks and the rest is rebuilt locally from the
manifest. In HW3 the same licence status became an access rule: the MCP server answers 403 for a restricted
document.

**Lesson.** The agent did what I asked, get the data, but it did not ask whether we may; that question had to
come from me, and answering it late cost a history rewrite.

## 2. The budget limit, wrong twice (`agent_loop.py`)

**Asked.** An agent loop with limits on steps, tokens, dollars and time, as in lesson 11, with a partial answer
when a limit is hit.

**Done well.** The first version (`b76f904`) had all the limits, the stop reason in the trace and a final call
without tools, and it came with offline tests driven by a fake model.

**Rewritten.** One of those tests failed: the loop checked the budget after spending, so it stopped at 0.0065 USD
with a 0.004 limit. The agent changed it to check ahead (the next call costs at least as much as the last). The
first real eval run then found a second gap: in task a26 the model asked for 31 tool calls in one step, and the
next call carried all their results, 0.024 USD on a 0.02 budget. The check was rewritten again (`c43ecd2`): it
counts the new tool results, keeps the final answer in reserve and skips the calls of a step that would leave no
room for it. A test reproduces the 31 calls.

**Lesson.** The same idea needed two rounds because "the next call costs like the last one" was a guess; only the
real run showed what the model actually does.

## 3. A safety check that passed its own test (`tool_runner.py`)

**Asked.** When a required parameter is missing, the agent must ask instead of guessing. The model ignored this
rule in the prompt and saved a report under a title it invented (task a23).

**Done well.** The agent moved the rule into code: `save_report` runs only with a title the user gave.

**Rewritten.** The first check looked for the title as a substring of the user's message, with a unit test that
passed. The next eval run saved the report again: the model had built its title from the words of the question,
so the substring was there. The check now accepts only a title the user named in quotes or after "pod tytułem",
"title", "з назвою" (`c43ecd2`), with a test that uses the exact question of a23.

**Lesson.** A test written by the same agent as the code shares its blind spot; the eval on a real model, with
the trace to read, is what caught it.

## 4. Code I could not read (comments, file names, `ARCHITECTURE.md`)

**Asked.** First, short comments on how each important function would look in Node.js.

**Done well.** The agent added them quickly and they were accurate.

**Rewritten.** They were one long line each and unreadable; as multi-line blocks they were readable but still the
wrong idea: I did not need translations, I needed to know what each function does and how the files call each
other. They were all replaced (`38a797b`): every function got a docstring, every module a header saying who calls
it and when, files were renamed by what they do (`execute.py` became `tool_runner.py`, `loop.py` became
`agent_loop.py`, `run.py` became `cli.py`), and `ARCHITECTURE.md` got diagrams for every homework and a table of
every file. The agent also built an interactive map of the code that I could click through.

**Lesson.** The agent optimised for what I literally asked; what I needed came out only after I tried the result.
Since then every new file comes with docstrings and a row in the file table of `ARCHITECTURE.md`.

## 5. The task set: the agent's draft and my review (`evals/agent_tasks.json`)

**Asked.** At least 15 tasks with deterministic checks, including one per fault.

**Done well.** A draft of 27 tasks in one go, reusing the reviewed questions of HW2, with a lint that checks the
set itself: duplicate ids, unknown tools, a fault kind without a task. The lint caught a real mistake before any
run: task a11 accepted "7200" as the answer, which is also a part of "720000".

**Rewritten.** I could not review a JSON file, so the agent built a review page (one card per task, the question
translated, the checks in plain words, buttons keep, change, remove) and read my decisions from it. In my review I
removed one task and changed ten: for example the "[not found]" marker became a plain sentence in the user's
language, and in the injection task a28 two of the accepted warning words ("zignoruj", "instrukcje") occurred in
the injected document itself, so an answer that only quoted it would pass (`8cf1d35`, with a test). Later a check
failed a correct Sonnet answer because Polish declines "pobyt stały" into "pobytem stałym"; I decided to correct the
check and rescore the saved runs, and the report shows both numbers.

**Lesson.** The checks are only as good as the review of their words; the agent wrote the mechanics well and the
wording badly, because the wording needs the language and the domain.

## 6. Tuning on the measuring set, and rules I did not remember making

**Asked.** Fix the failures of the injection and conflict tasks (a28, a29).

**Done well.** The agent found the real cause in the traces: `doc_type` had no value for guides, so the model
filtered them out (`d5dac4c`), and it kept every change as a new prompt or tool-description version with its
effect in the changelog.

**Rewritten.** After a stricter prompt v4 and a switch to Sonnet passed exactly the failing tasks, I asked whether
this was tuning to the test, as in the feedback on an earlier homework. It was, and the agent said so: v4 and the
model choice were made on the same tasks that measure them. The changelog and the report say this openly; a
held-out set is the step that is still missing. In the same week I found that a rule in `CLAUDE.md` ("do not push
working branches") had been proposed by the agent in HW1 and accepted by me without noticing; I changed it
(`4531771`).

**Lesson.** The agent follows the instructions it is given, including the ones I no longer remember giving.

## How I checked the generated code

- **Tests without a network** for every part (201 tests): a fake model plays scripted tool calls, the MCP server
  runs in memory, the memory store uses an in-memory SQLite database. `make test` and ruff run in CI.
- **Evals with traces** on the real model after every change, three runs each; the cause of every failure was
  found in its trace before a fix (`evals/runs/agent_traces/`).
- **A diff before every commit.** No commit was made without my yes; twice the auto-mode classifier of Claude
  Code also refused a commit that I had not approved, and the agent waited instead of working around it.
- **Reading pages instead of JSON**: the code map, the review page of the task set and an explainer of the evals
  were published as artifacts so that I could check them without reading Python.

## The agent's instructions in this repository

- [`CLAUDE.md`](CLAUDE.md): the rules of the repository (English everywhere except the plans, do not invent data,
  dev and test sets, append-only prompts, models, what is never committed, git workflow).
- [`.claude/skills/`](.claude/skills): `run-experiment` (how to run and compare configurations), `prompt-iteration`
  (how to change a prompt without overfitting), `release-check` (what to verify before a tag or a submission).
- The plans the agent worked from: [`HW3_PLAN.md`](HW3_PLAN.md) and [`PROJECT_PLAN.md`](PROJECT_PLAN.md).
