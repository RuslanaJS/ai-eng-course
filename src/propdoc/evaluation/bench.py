"""HW4 benchmark: speed and cost of the agent on a fixed set of questions, with quality checked on the way.

    make bench ARGS="--list"                  # the questions and an estimate of the price, no model calls
    make bench ARGS="--label before"          # every question 3 times -> evals/runs/bench_before.json
    make bench ARGS="--compare"               # all saved runs side by side (before / after)

What one run measures, per question (from the trace that agent_loop records):
    ttft      seconds until the first text of the model reached the listener (what a user waits for before
              anything is written on the page); the whole time if no text came at all
    e2e       seconds of the whole request
    stages    ms of the model calls, of the tool calls, and inside search_docs the search stages that the
              MCP server measured: embed (the query vector), vector (Qdrant), bm25, rerank
    tokens    input (the whole prompt), output, read from and written to the prompt cache
    cost      USD of the model calls (llm.usd, with the cache prices) and of the query embeddings
              (one Gemini call per search_docs call, its tokens estimated as characters / 4)
    quality   agent_eval.score(): the same deterministic checks as `make eval-agent`

Runs: every question once (run 1), then again (runs 2, 3, ...). Run 1 is reported apart as "cold": its
first question pays for loading the index and the reranker in the MCP server, and no question has the
prompt cache warm yet. p50/p95/p99 of "warm" come from the later runs. With 20 questions x 2 warm runs
there are 40 values, so p99 is close to the slowest one; the report says so.

The questions are tasks of evals/agent_tasks.json (QUESTIONS): only ones that need no faults, no earlier
sessions and no side effect, so every run does the same work. Every run calls the real model and spends
money; --max-total-usd stops the run when the total passes it.

Who uses it: `make bench`. It builds the agent exactly as agent_eval.run_all() does (one model client,
one MCP server as a subprocess) and runs the questions one after another, so their times do not mix.
"""

import argparse
import asyncio
import contextlib
import json
import statistics
from datetime import date

from ..agent.agent_loop import LIMITS
from ..agent.llm import MODEL, PRICE, Claude
from ..agent.mcp_client import McpTools, merge
from ..agent.prompts import SYSTEM, TOOLS, load_tool_specs, system_prompt
from ..agent.tools import Corpus
from .agent_eval import RUNS, load_tasks, run_task, score

# 20 questions: laws, NBP reports, calculations, a greeting, two the corpus cannot answer, prices with widgets
QUESTIONS = ["a01", "a02", "a03", "a04", "a07", "a08", "a10", "a11", "a12", "a14", "a15", "a28", "a05",
             "a33", "a34", "a35", "a36", "a38", "a40", "a41"]
EMBED_USD_PER_M = 0.20  # gemini-embedding-2, text input, paid tier; checked on 2026-12-13
PRICES_CHECKED = "2026-12-13"  # Anthropic and Google price pages
CHARS_PER_TOKEN = 4  # estimate for the query embedding (Gemini returns no token count here)
STAGES = ("model", "tools", "embed", "vector", "bm25", "rerank", "other")


def percentile(values, p):
    """Linear interpolation between the closest ranks, p in 0..100 (None for no values)."""
    if not values:
        return None
    s = sorted(values)
    k = (len(s) - 1) * p / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return round(s[lo] + (s[hi] - s[lo]) * (k - lo), 2)


def embed_usd(trace):
    """USD of the query embeddings of one request: one Gemini call per search_docs call that ran."""
    chars = sum(len(c["input"].get("query", "")) for c in trace["tool_calls"]
                if c["name"] == "search_docs" and c["status"] == "ok")
    return chars / CHARS_PER_TOKEN * EMBED_USD_PER_M / 1e6


def row_of(task, run_no, trace, s):
    """One benchmark row from a trace: times, stages, tokens, cost and the quality verdict."""
    t = trace["timing"]
    return {"id": task["id"], "kind": task["kind"], "run": run_no, "pass": s["pass"],
            "ttft": trace["ttft"] if trace["ttft"] is not None else trace["seconds"], "e2e": trace["seconds"],
            "stages": {"model": t["model"], "tools": t["tools"], "other": t["other"], **t["search"]},
            "first_call_ttft_ms": t["first_call_ttft"], "steps": len(trace["steps"]),
            "searches": sum(c["name"] == "search_docs" for c in trace["tool_calls"]),
            "tokens_in": trace["tokens_in"], "tokens_out": trace["tokens_out"],
            "cache_read": trace["cache_read"], "cache_write": trace["cache_write"],
            "usd_llm": round(trace["usd"], 6), "usd_embed": round(embed_usd(trace), 8), "stop": trace["stop"]}


def summary(rows):
    """Percentiles of ttft and e2e, mean stage times, tokens, cost per request and per 1000, quality."""
    if not rows:
        return {}
    mean = lambda xs: round(statistics.mean(xs), 1)
    prompt = sum(r["tokens_in"] for r in rows)
    usd = statistics.mean(r["usd_llm"] + r["usd_embed"] for r in rows)
    return {"n": len(rows), "quality": round(sum(r["pass"] for r in rows) / len(rows), 3),
            **{f"{m}_p{p}": percentile([r[m] for r in rows], p) for m in ("ttft", "e2e") for p in (50, 95, 99)},
            "stages_ms": {st: mean([r["stages"].get(st, 0) for r in rows]) for st in STAGES},
            "steps": mean([r["steps"] for r in rows]), "searches": mean([r["searches"] for r in rows]),
            "tokens_in": mean([r["tokens_in"] for r in rows]), "tokens_out": mean([r["tokens_out"] for r in rows]),
            "cached_share": round(sum(r["cache_read"] for r in rows) / prompt, 3) if prompt else 0.0,
            "usd_llm": round(statistics.mean(r["usd_llm"] for r in rows), 5),
            "usd_embed": round(statistics.mean(r["usd_embed"] for r in rows), 7),
            "usd_per_request": round(usd, 5), "usd_per_1000": round(usd * 1000, 2)}


async def bench(args, tasks):
    """Every task args.runs times through one agent and one MCP server; returns the rows."""
    corpus = Corpus()
    specs, system = load_tool_specs(args.tools), system_prompt(args.system)
    llm, rows, total = Claude(args.model, cache=not args.no_cache), [], 0.0

    async def listen(event):
        """The run needs a listener so that the loop records the time to the first text."""

    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(llm.close)
        mcp = await stack.enter_async_context(McpTools())
        specs, remote = merge(specs, {"search_docs": None, "get_document": None}, mcp)
        for run_no in range(1, args.runs + 1):
            for t in tasks:
                if total >= args.max_total_usd:
                    print(f"stopped: spent ${total:.2f}, the limit is ${args.max_total_usd}")
                    return rows
                task = {**t, "limits": {"max_usd": args.max_usd, **t.get("limits", {})}}
                trace, files = await run_task(llm, task, corpus, specs, system, run_no, remote, on_event=listen)
                r = row_of(t, run_no, trace, score(trace, t, files))
                rows.append(r)
                total += r["usd_llm"] + r["usd_embed"]
                st = r["stages"]
                print(f"  run {run_no} {t['id']}: ttft {r['ttft']:5.1f} s  e2e {r['e2e']:5.1f} s  "
                      f"model {st['model'] / 1000:4.1f} s  rerank {st.get('rerank', 0) / 1000:4.1f} s  "
                      f"embed {st.get('embed', 0) / 1000:4.1f} s  ${r['usd_llm']:.4f}  "
                      f"{'pass' if r['pass'] else 'FAIL'}", flush=True)
    return rows


def show(name, s):
    """Print the summary of one group of rows."""
    if not s:
        return
    st = s["stages_ms"]
    print(f"\n{name}: {s['n']} requests, quality {s['quality']:.0%}")
    print(f"  first text  p50 {s['ttft_p50']} s, p95 {s['ttft_p95']} s, p99 {s['ttft_p99']} s")
    print(f"  whole       p50 {s['e2e_p50']} s, p95 {s['e2e_p95']} s, p99 {s['e2e_p99']} s")
    print("  stages, mean ms: " + ", ".join(f"{k} {v:.0f}" for k, v in st.items()))
    print(f"  {s['steps']} model calls, {s['searches']} searches; tokens in {s['tokens_in']:.0f} "
          f"(from cache {s['cached_share']:.0%}), out {s['tokens_out']:.0f}")
    print(f"  cost ${s['usd_per_request']:.4f} per request (model ${s['usd_llm']:.4f}, embeddings "
          f"${s['usd_embed']:.6f}) -> ${s['usd_per_1000']:.2f} per 1000")


def compare():
    """All saved benchmark runs side by side, warm rows."""
    files = sorted(RUNS.glob("bench_*.json"), key=lambda p: p.stat().st_mtime)
    print(f"{'run':<14}{'quality':>8}{'ttft p50':>10}{'ttft p95':>10}{'e2e p50':>9}{'e2e p95':>9}"
          f"{'e2e p99':>9}{'cache':>7}{'$/1000':>9}")
    for f in files:
        w = json.loads(f.read_text(encoding="utf-8"))["warm"]
        if w:
            print(f"{f.stem[6:]:<14}{w['quality']:>8.0%}{w['ttft_p50']:>9.1f}s{w['ttft_p95']:>9.1f}s"
                  f"{w['e2e_p50']:>8.1f}s{w['e2e_p95']:>8.1f}s{w['e2e_p99']:>8.1f}s{w['cached_share']:>7.0%}"
                  f"{w['usd_per_1000']:>9.2f}")
    return 0


def main(argv=None):
    """List the questions, compare saved runs, or run the benchmark and save it."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="run", help="name of the run, e.g. before, cache")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only", default="", help="comma-separated task ids instead of QUESTIONS")
    parser.add_argument("--list", action="store_true", help="print the questions and the estimated price")
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--system", default=SYSTEM)
    parser.add_argument("--tools", default=TOOLS)
    parser.add_argument("--no-cache", action="store_true", help="without the prompt cache (the run before it)")
    parser.add_argument("--max-usd", type=float, default=LIMITS["max_usd"], help="budget of one request")
    parser.add_argument("--max-total-usd", type=float, default=6.0, help="stop the run when the total passes it")
    args = parser.parse_args(argv)

    if args.compare:
        return compare()
    tasks = load_tasks(set(args.only.split(",")) if args.only else set(QUESTIONS))
    if args.list:
        for t in tasks:
            print(f"{t['id']} {t['kind']:<10} {t['question']}")
        print(f"{len(tasks)} questions x {args.runs} runs; at about $0.07 per request (HW3 traces) "
              f"about ${len(tasks) * args.runs * 0.07:.2f}")
        return 0
    print(f"model {args.model} | {args.system} | {args.tools} | {len(tasks)} questions x {args.runs} runs")
    rows = asyncio.run(bench(args, tasks))
    cold, warm = [r for r in rows if r["run"] == 1], [r for r in rows if r["run"] > 1]
    result = {"label": args.label, "date": date.today().isoformat(), "model": args.model, "system": args.system,
              "prompt_cache": not args.no_cache,
              "tools": args.tools, "prices": {"model_usd_per_m": PRICE.get(args.model),
                                              "embed_usd_per_m": EMBED_USD_PER_M, "checked": PRICES_CHECKED},
              "cold_start": rows[0] if rows else None, "cold": summary(cold), "warm": summary(warm), "rows": rows}
    show("cold (run 1)", result["cold"])
    show("warm (runs 2+)", result["warm"])
    if rows:
        print(f"\nfirst request of the process: ttft {rows[0]['ttft']} s, e2e {rows[0]['e2e']} s")
    out = RUNS / f"bench_{args.label}.json"
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
