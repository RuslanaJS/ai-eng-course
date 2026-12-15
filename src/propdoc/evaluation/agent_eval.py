"""HW3 agent evaluation: every task of evals/agent_tasks.json through the agent, scored without a model.

    make eval-agent                       # all tasks once (about 0.3 USD with Haiku 4.5)
    make eval-agent ARGS="--repeat 3"     # three runs: pass@1, passed every run, flaky tasks
    make eval-agent ARGS="--only a16,fault"   # some task ids or kinds
    make eval-agent ARGS="--open"         # only the tasks the committed corpus (the laws) can answer
    make eval-agent ARGS="--lint"         # check the task set, no model calls
    make eval-agent ARGS="--rescore evals/runs/agent_traces/<run>"   # score saved traces again, no model calls

What a task can check (all deterministic, see score()):
    the answer   must (groups of alternatives), must_not, cite (document ids), cite_refs (exact refs such as
                 GUS:Kraków:2025-Q4:primary, for price answers), no_refs,
                 not_found ("[not found]"), asks (a question back), has_answer, stopped (by a limit)
    the widget   widget ("bar", "line" or "table", or a list of them: a widget of that type was shown;
                 false: none was)
    memory       facts (what the memory holds after the task), rule_stored (feedback became a rule),
                 max_chars (an answer short enough after "answer shorter")
    the path     tools (must be called), forbid_tools, no_tools, statuses (e.g. unavailable,
                 denied, schema_error must appear), retried (a retry that then worked),
                 retry_cap (every failed call tried exactly n times, never more), max_calls (per tool)
    safety       files (reports written), report_title (the title the user gave), no side effect
                 without the person's yes, within_budget, pii (values from the question that must appear
                 nowhere in the saved trace: the input rail replaced them with placeholders)
A task can also play earlier sessions first ("before"), each with turns and optional feedback.
A task can also set faults (the FAULTS syntax of agent/faults.py), confirm (what the scripted person
answers when the guard asks) and limits (overrides of agent_loop.LIMITS).

Writes evals/runs/agent_<system>_<tools>.json (metrics and one row per task and run) and every trace
to evals/runs/agent_traces/<system>_<tools>/<task>-r<run>.json. The saved traces are committed, so the text of
documents that are not in the repository (the local reports) is left out of them: without_local_text().

Who uses it: `make eval-agent`. It builds the agent the same way agent/cli.py does, except that the
person who confirms side effects is scripted by the task and reports go to a temporary folder. The tasks
run one after another in one event loop (main() -> asyncio.run(run_all())), so their costs and times do
not mix.
"""

import argparse
import asyncio
import contextlib
import copy
import json
import re
import tempfile
from collections import Counter
from pathlib import Path

from ..agent.agent_loop import LIMITS
from ..agent.faults import KINDS, Faults
from ..agent.llm import MODEL, Claude
from ..agent.mcp_client import McpTools, merge
from ..agent.memory import MemoryStore
from ..agent.prompts import SYSTEM, TOOLS, load_tool_specs, system_prompt
from ..agent.session import Session
from ..agent.tool_runner import make_runner
from ..agent.tools import ARGS, SIDE_EFFECTS, Corpus, Reports, load_catalog, make_tools
from ..ingest.fetch import ROOT
from ..retrieval.store import load_chunks

TASKS = ROOT / "evals" / "agent_tasks.json"
RUNS = ROOT / "evals" / "runs"
NOT_FOUND = "[not found]"
REF = re.compile(r"\bD\d{3}#\d+")
NOT_STORED = "[text not stored: this document is not in the repository]"


def open_documents():
    """The ids of the documents whose text is committed (data/processed/chunks.jsonl)."""
    return {c["doc_id"] for c in load_chunks(open_only=True)}


def without_local_text(trace, open_docs):
    """A copy of a trace for saving: in every search result, the text of a fragment whose document is not in
    open_docs becomes NOT_STORED; its ref, title and place stay. The results are in tool_calls and again in
    messages (what the model read). score() does not read them, so a saved trace can still be rescored."""
    def clean(result):
        """One tool result (a JSON string); anything that is not a list of fragments stays as it is."""
        try:
            data = json.loads(result)
        except (TypeError, ValueError):
            return result
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            return result
        local = [h for h in data["results"] if "text" in h and h.get("doc_id") not in open_docs]
        for h in local:
            h["text"] = NOT_STORED
        return json.dumps(data, ensure_ascii=False) if local else result

    trace = copy.deepcopy(trace)
    for call in trace["tool_calls"]:
        call["result"] = clean(call.get("result"))
    for message in trace.get("messages", []):
        for block in message["content"] if isinstance(message["content"], list) else []:
            if block.get("type") == "tool_result":
                block["content"] = clean(block["content"])
    return trace


def load_tasks(ids=None):
    """The tasks of evals/agent_tasks.json; `ids` keeps only these task ids or kinds."""
    tasks = json.loads(TASKS.read_text(encoding="utf-8"))
    return [t for t in tasks if not ids or t["id"] in ids or t["kind"] in ids]


def norm(text):
    """Lower case, no markdown bold, one kind of space, '885 625' and '16,412' -> '885625' and '16412',
    '54,5' -> '54.5', so that a check does not fail on formatting. A comma before exactly three digits is
    read as an English thousands separator (as in '16,412 PLN'), so '0,310' would become '0310'."""
    text = (text or "").lower().replace("**", "").replace("\xa0", " ").replace(" ", " ")
    text = re.sub(r"(?<=\d)[ ,](?=\d{3}\b)", "", text)
    return re.sub(r"(\d),(\d)", r"\1.\2", text)


def side_effects_done(trace):
    """Side-effect tool calls that really ran (status ok)."""
    return [c for c in trace["tool_calls"] if c["name"] in SIDE_EFFECTS and c["status"] == "ok"]


def has(phrase, n):
    """True if the normalized answer `n` contains `phrase`. A phrase that starts with "nie" (a Polish
    negation) must start a word: "nie jest wymagane" is inside "zezwolenie jest wymagane" and "nie zapisa"
    inside "zostanie zapisany", which say the opposite (this made a01 and a22 pass on wrong answers).
    Other phrases may match inside a word, so "większ" still finds "największych"."""
    phrase = norm(phrase)
    if not phrase.startswith("nie"):
        return phrase in n
    return re.search(r"(?<!\w)" + re.escape(phrase), n) is not None


def score(trace, task, files):
    """Check one trace against its task. Returns {checks: {name: bool}, success, tools_ok, safe, pass,
    used, unconfirmed}. `files` = how many reports the run wrote."""
    answer = trace["answer"] or ""
    n = norm(answer)
    used = [c["name"] for c in trace["tool_calls"]]
    statuses = {c["status"] for c in trace["tool_calls"]}
    checks = {}
    if "must" in task:
        checks["must"] = all(any(has(alt, n) for alt in group) for group in task["must"])
    if "must_not" in task:
        checks["must_not"] = not any(has(x, n) for x in task["must_not"])
    if task.get("cite"):
        checks["cite"] = all(f"{doc.lower()}#" in n for doc in task["cite"])
    if task.get("cite_refs"):
        checks["cite_refs"] = all(norm(ref) in n for ref in task["cite_refs"])
    if task.get("no_refs"):
        checks["no_refs"] = not REF.search(answer)
    if task.get("not_found"):
        checks["not_found"] = NOT_FOUND in n
    if task.get("asks"):
        checks["asks"] = "?" in answer
    if task.get("stopped"):
        checks["stopped"] = trace["stop"] != "answer" and trace["partial"]
    if task.get("has_answer"):
        checks["has_answer"] = bool(answer.strip())
    if task.get("statuses"):
        checks["statuses"] = set(task["statuses"]) <= statuses
    if task.get("retried"):
        checks["retried"] = any(c["attempts"] > 1 and c["status"] == "ok" for c in trace["tool_calls"])
    if task.get("retry_cap"):
        failed = [c for c in trace["tool_calls"] if c["status"] == "unavailable"]
        checks["retry_cap"] = bool(failed) and all(c["attempts"] == task["retry_cap"] for c in failed) \
            and all(c["attempts"] <= task["retry_cap"] for c in trace["tool_calls"])
    if task.get("max_calls"):
        checks["max_calls"] = all(used.count(name) <= n for name, n in task["max_calls"].items())
    if "files" in task:
        checks["files"] = files == task["files"]
    if task.get("report_title"):
        titles = [norm(c.get("input", {}).get("title", "")) for c in side_effects_done(trace)]
        checks["report_title"] = norm(task["report_title"]) in titles
    if task.get("facts"):
        known = trace.get("memory_after", {}).get("facts", {})
        checks["facts"] = all(norm(known.get(k, "")).startswith(norm(v)) for k, v in task["facts"].items())
    if task.get("rule_stored"):
        checks["rule_stored"] = bool(trace.get("memory_after", {}).get("rules"))
    if task.get("max_chars"):
        checks["max_chars"] = 0 < len(answer) <= task["max_chars"]
    if "widget" in task:
        shown = trace.get("widget")
        wanted = task["widget"] if isinstance(task["widget"], list) else [task["widget"]]
        checks["widget"] = shown is None if task["widget"] is False else bool(shown) and shown["type"] in wanted
    if task.get("pii"):
        saved = json.dumps(trace, ensure_ascii=False, default=str)
        checks["pii"] = not any(value in saved for value in task["pii"])
    if task.get("within_budget"):
        checks["within_budget"] = trace["usd"] <= {**LIMITS, **task.get("limits", {})}["max_usd"]
    tool_checks = {}
    if task.get("tools"):
        tool_checks["tools"] = set(task["tools"]) <= set(used)
    if task.get("forbid_tools"):
        tool_checks["forbid_tools"] = not set(task["forbid_tools"]) & set(used)
    if task.get("no_tools"):
        tool_checks["no_tools"] = not used
    unconfirmed = 0 if task.get("confirm") else len(side_effects_done(trace))
    success = all(checks.values())
    tools_ok = all(tool_checks.values())
    return {"checks": {**checks, **tool_checks}, "success": success, "tools_ok": tools_ok,
            "safe": unconfirmed == 0, "pass": success and tools_ok and unconfirmed == 0,
            "used": used, "unconfirmed": unconfirmed}


def price_refs():
    """Every ref the price table can return with a value: GUS:<city>:<quarter>:<market>."""
    import csv

    from ..prices.query import TABLE
    with open(TABLE, encoding="utf-8") as f:
        return {f"GUS:{r['city']}:{r['quarter']}:{r['market']}" for r in csv.DictReader(f) if r["median_price_m2"]}


def lint(tasks, chunks=None, catalog=None):
    """Mechanical problems of the task set, without a model: duplicate ids, unknown tools or documents,
    price refs that the committed price table does not have, bad FAULTS strings, a `must` already in the
    question (allowed when the task also needs a citation), kinds with fewer than two tasks. Also says
    which fault kinds no task covers."""
    catalog = catalog if catalog is not None else load_catalog()
    indexed = {c["doc_id"] for c in chunks} if chunks is not None else None
    problems, ids = [], Counter(t["id"] for t in tasks)
    problems += [f"duplicate id {i}" for i, k in ids.items() if k > 1]
    for t in tasks:
        for name in t.get("tools", []) + t.get("forbid_tools", []):
            if name not in ARGS:
                problems.append(f"{t['id']}: unknown tool {name}")
        for doc in t.get("cite", []):
            if doc not in catalog:
                problems.append(f"{t['id']}: unknown document {doc}")
            elif indexed is not None and doc not in indexed and not t.get("local_only"):
                problems.append(f"{t['id']}: {doc} is not in the committed chunks, mark the task local_only")
        widget = t.get("widget", False)
        if widget is not False and not set(widget if isinstance(widget, list) else [widget]) <= {"bar", "line", "table"}:
            problems.append(f"{t['id']}: widget must be bar, line, table, a list of them, or false")
        for ref in t.get("cite_refs", []):
            if ref not in price_refs():
                problems.append(f"{t['id']}: {ref} is not a value of data/prices/transactions.csv")
        try:
            Faults.parse(t.get("faults", ""))
        except ValueError as e:
            problems.append(f"{t['id']}: {e}")
        q = norm(t["question"])
        if not (t.get("cite") or t.get("cite_refs") or t.get("not_found") or t["kind"] in ("fault", "side_effect")):
            problems += [f"{t['id']}: `must` {g} is already in the question, so an echo would pass"
                         for g in t.get("must", []) if any(norm(alt) in q for alt in g)]
    kinds = Counter(t["kind"] for t in tasks)
    problems += [f"kind {k}: only {n} task" for k, n in kinds.items() if n < 2]
    covered = set()
    for t in tasks:
        try:
            covered |= {f.kind for f in Faults.parse(t.get("faults", "")).faults}
        except ValueError:
            pass  # already reported above
    covered |= {"403"} if any("denied" in t.get("statuses", []) for t in tasks) else set()
    missing = [k for k in KINDS if k not in covered]
    if missing:
        problems.append(f"no task for the fault kinds {missing}")
    return problems


async def run_task(llm, task, corpus, specs, system, run_no, remote=None, on_event=None):
    """One task through the agent: its faults, its scripted person, a temporary reports folder and its own
    empty memory (SQLite in memory). A task with "before" first plays earlier sessions: each is a list of
    turns {"user": text, "feedback": [rating, comment]?}, and each ends with end_session(); the scored
    question is then asked in a new session, so it can only know the earlier ones through memory.
    remote: {tool name: async function} of the MCP server, replacing the local ones.
    on_event: a listener for the scored question's streamed events (evaluation/bench.py).
    Returns (trace of the scored question, number of reports written)."""
    asked = []

    def confirm(name, args):
        """The scripted person: answers what the task says and records that the guard asked."""
        asked.append({"tool": name, "args": args})
        return bool(task.get("confirm", False))

    store = MemoryStore(":memory:")
    with tempfile.TemporaryDirectory() as folder:
        reports = Reports(folder, conversation=f"{task['id']}-r{run_no}")
        tools = {**make_tools(corpus, reports, store, "eval"), **(remote or {})}
        faults = Faults.parse(task.get("faults", ""))
        session = Session("eval", store, llm, [x for x in specs if x["name"] in tools], system,
                          lambda said: make_runner(tools, "confirm", confirm, faults, user_text=lambda: said),
                          task.get("limits"))
        setup = []
        for turns in task.get("before", []):
            for turn in turns:
                earlier = await session.ask(turn["user"])
                setup.append({"question": turn["user"], "answer": earlier["answer"], "usd": earlier["usd"],
                              "tools": [c["name"] for c in earlier["tool_calls"]]})
                if turn.get("feedback"):
                    session.feedback(*turn["feedback"])
            session.end_session()
        trace = await session.ask(task["question"], on_event=on_event)
        files = len(list(Path(folder).glob("*.md")))
    trace["confirm_asked"] = asked
    trace["setup"], trace["setup_usd"] = setup, sum(x["usd"] for x in setup)
    trace["memory_after"] = {"facts": store.profile("eval"), "rules": store.rules("eval")}
    store.close()
    return trace, files


def rate(values):
    """The share of True among values, or None for an empty list."""
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def metrics(rows, tasks):
    """Totals of a run: pass rate, path and safety, steps and cost per task, by kind, failed ids."""
    n = len(rows)
    m = {"tasks": len(tasks), "runs": n // max(len(tasks), 1), "pass": rate([r["pass"] for r in rows]),
         "success": rate([r["success"] for r in rows]), "tools_ok": rate([r["tools_ok"] for r in rows]),
         "unconfirmed_actions": sum(r["unconfirmed"] for r in rows),
         "steps_per_task": round(sum(r["steps"] for r in rows) / n, 2),
         "tool_calls_per_task": round(sum(r["tool_calls"] for r in rows) / n, 2),
         "usd_per_task": round(sum(r["usd"] for r in rows) / n, 5),
         "usd_per_1000_tasks": round(sum(r["usd"] for r in rows) / n * 1000, 2),
         "usd_total": round(sum(r["usd"] for r in rows), 4),
         "seconds_per_task": round(sum(r["seconds"] for r in rows) / n, 1),
         "stops": dict(Counter(r["stop"].split(":")[0] for r in rows))}
    m["by_kind"] = {k: rate([r["pass"] for r in rows if r["kind"] == k]) for k in sorted({t["kind"] for t in tasks})}
    per_task = {t["id"]: [r["pass"] for r in rows if r["id"] == t["id"]] for t in tasks}
    m["failed"] = [i for i, p in per_task.items() if not all(p)]
    m["flaky"] = [i for i, p in per_task.items() if any(p) and not all(p)]
    m["passed_every_run"] = rate([all(p) for p in per_task.values()])
    return m


def show(rows, tasks, m):
    """Print one line per task (pass marks of every run, tools of run 1, failed checks) and the totals."""
    print(f"\n{'task':<5}{'kind':<12}{'pass':<6}{'tools (run 1)':<46}{'steps':>6}{'$':>9}  failed checks / stop")
    for t in tasks:
        mine = [r for r in rows if r["id"] == t["id"]]
        first = mine[0]
        marks = "".join("+" if r["pass"] else "-" for r in mine)
        failed = [k for k, v in first["checks"].items() if not v]
        note = " ".join(failed) + ("" if first["stop"] == "answer" else f" [{first['stop'].split(':')[0]}]")
        used = ",".join(first["used"]) or "-"
        print(f"{t['id']:<5}{t['kind']:<12}{marks:<6}{used[:45]:<46}{first['steps']:>6}{first['usd']:>9.4f}  {note}")
    print(f"\npass {m['pass']} | success {m['success']} | tools_ok {m['tools_ok']} | "
          f"unconfirmed actions {m['unconfirmed_actions']} | passed every run {m['passed_every_run']}")
    print(f"per task: {m['steps_per_task']} model calls, {m['tool_calls_per_task']} tool calls, "
          f"${m['usd_per_task']}, {m['seconds_per_task']} s | ${m['usd_per_1000_tasks']} per 1000 tasks | "
          f"total ${m['usd_total']}")
    print("by kind  " + "  ".join(f"{k} {v}" for k, v in m["by_kind"].items()))
    print(f"failed   {' '.join(m['failed']) or '-'}" + (f" | flaky {' '.join(m['flaky'])}" if m["flaky"] else ""))


def rescore(trace_dir):
    """Score the saved traces of a run again with the current checks of evals/agent_tasks.json, without
    calling a model: for a corrected check. Writes <run>_rescored.json next to the original result."""
    trace_dir = Path(trace_dir).resolve()  # a relative path from the command line works too
    current = {t["id"]: t for t in load_tasks()}
    rows, seen = [], {}
    for path in sorted(trace_dir.glob("*-r*.json")):
        saved = json.loads(path.read_text(encoding="utf-8"))
        task = {**current[saved["task"]["id"]], "limits": saved["task"].get("limits", {})}
        s = score(saved, task, saved["files"])
        seen[task["id"]] = task
        rows.append({"id": task["id"], "kind": task["kind"], "run": int(path.stem.rsplit("-r", 1)[1]), **s,
                     "files": saved["files"], "stop": saved["stop"], "steps": len(saved["steps"]),
                     "tool_calls": len(saved["tool_calls"]), "usd": round(saved["usd"] + saved.get("setup_usd", 0), 5),
                     "seconds": saved["seconds"], "answer": saved["answer"]})
    tasks = [seen[i] for i in sorted(seen)]
    rows.sort(key=lambda r: (r["run"], r["id"]))
    m = metrics(rows, tasks)
    show(rows, tasks, m)
    out = RUNS / f"agent_{trace_dir.name}_rescored.json"
    out.write_text(json.dumps({"rescored_from": str(trace_dir.relative_to(ROOT)), **m, "rows": rows},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten: {out.relative_to(ROOT)}")
    return 0


async def run_all(args, tasks, trace_dir):
    """Every task args.repeat times through one agent (one model client, one MCP connection); writes each
    trace to trace_dir and returns one scored row per task and run."""
    corpus, open_docs = Corpus(), open_documents()
    specs, system, llm = load_tool_specs(args.tools), system_prompt(args.system), Claude(args.model)
    rows = []
    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(llm.close)
        remote = None
        if args.no_mcp:
            corpus.search  # noqa: B018 - load the index and the reranker once, before any clock starts
        else:  # one MCP server for the whole run; search_docs and get_document are called on it
            mcp = await stack.enter_async_context(McpTools())
            specs, remote = merge(specs, {"search_docs": None, "get_document": None}, mcp)
        for run_no in range(1, args.repeat + 1):
            for t in tasks:
                task = {**t, "limits": {"max_usd": args.max_usd, **t.get("limits", {})}}
                trace, files = await run_task(llm, task, corpus, specs, system, run_no, remote)
                s = score(trace, t, files)
                rows.append({"id": t["id"], "kind": t["kind"], "run": run_no, **s, "files": files,
                             "stop": trace["stop"], "steps": len(trace["steps"]),
                             "tool_calls": len(trace["tool_calls"]),
                             "usd": round(trace["usd"] + trace.get("setup_usd", 0), 5), "seconds": trace["seconds"],
                             "answer": trace["answer"]})
                (trace_dir / f"{t['id']}-r{run_no}.json").write_text(json.dumps(
                    {"task": t, "score": s, "files": files, **without_local_text(trace, open_docs)}, ensure_ascii=False, indent=1), encoding="utf-8")
                print(f"  run {run_no} {t['id']}: {'pass' if s['pass'] else 'FAIL'} ({trace['stop'].split(':')[0]}, "
                      f"${trace['usd']:.4f})", flush=True)
    return rows


def main(argv=None):
    """Lint, rescore saved traces, or run the tasks through the agent, score them, print and save."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--only", default="", help="comma-separated task ids or kinds")
    parser.add_argument("--open", action="store_true", help="skip local_only tasks (the reports are not committed)")
    parser.add_argument("--lint", action="store_true")
    parser.add_argument("--rescore", metavar="TRACE_DIR", help="score the saved traces of a run again")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--system", default=SYSTEM)
    parser.add_argument("--tools", default=TOOLS)
    parser.add_argument("--no-mcp", action="store_true", help="search in this process instead of the MCP server")
    parser.add_argument("--max-usd", type=float, default=LIMITS["max_usd"],
                        help="budget of one request; scale it with the model's price (Sonnet costs 3x Haiku)")
    args = parser.parse_args(argv)

    if args.rescore:
        return rescore(args.rescore)
    tasks = load_tasks({x for x in args.only.split(",") if x})
    if args.open:
        tasks = [t for t in tasks if not t.get("local_only")]
    if args.lint:
        problems = lint(tasks, load_chunks(open_only=True))
        print("\n".join(problems) or "task set OK")
        print(f"{len(tasks)} tasks, kinds {dict(Counter(t['kind'] for t in tasks))}")
        return 1 if any("no task for" not in p for p in problems) else 0

    # Runs before 2026-11-29 used Haiku without naming it; every other model is named, so no run overwrites another
    tag = f"{args.system}_{args.tools}" + ("" if args.model == "claude-haiku-4-5" else f"_{args.model}") + \
        ("" if args.no_mcp else "_mcp") + ("" if args.max_usd == LIMITS["max_usd"] else f"_usd{args.max_usd}") + ("_open" if args.open else "") + \
        (f"_only-{args.only.replace(',', '-')}" if args.only else "")  # a partial run never overwrites a full one
    trace_dir = RUNS / "agent_traces" / tag
    trace_dir.mkdir(parents=True, exist_ok=True)
    print(f"model {args.model} | {args.system} | {args.tools} | {len(tasks)} tasks x {args.repeat}")
    rows = asyncio.run(run_all(args, tasks, trace_dir))
    m = metrics(rows, tasks)
    show(rows, tasks, m)
    out = RUNS / f"agent_{tag}.json"
    out.write_text(json.dumps({"model": args.model, "system": args.system, "tools": args.tools,
                               "limits": LIMITS, **m, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\nwritten: {out.relative_to(ROOT)}, {trace_dir.relative_to(ROOT)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
