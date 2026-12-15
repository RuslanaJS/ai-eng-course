"""The command line entry point: ask the agent one question in the terminal.

    make ask-agent Q="Czy obywatel Ukrainy potrzebuje zezwolenia na zakup mieszkania?"
    uv run python -m propdoc.agent.cli "..." --autonomy read_only    # side effects are blocked
    FAULTS=503@search_docs make ask-agent Q="..."                    # the search service is down
    uv run python -m propdoc.agent.cli "..." --no-mcp                 # search in this process, not over MCP
    PROPDOC_MCP_URL=http://127.0.0.1:8765/mcp make ask-agent Q="..."  # use a running server (make mcp-http)

What happens: main() runs ask() in an event loop (asyncio.run): ask() builds everything once (tools,
guard, model, prompts), starts the PropDoc MCP server (mcp_server/server.py) as a subprocess or connects
to the one in PROPDOC_MCP_URL (search_docs and get_document are called on it), awaits
agent_loop.run_agent(), prints the steps and the answer, and writes the full trace to
evals/runs/agent_traces/ask-<time>.json. When the agent wants a side effect (save_report),
ask_person() asks you in the terminal before anything is written.

How the agent files fit together:
    cli.py          builds and wires everything (this file)
    agent_loop.py   the loop: model -> tools -> model, limits, trace
    llm.py          one request to the Claude API
    fallback.py     the backup model when the main one does not answer
    prompts.py      system prompt and tool specs from prompts/
    tool_runner.py  one tool call: validation, guard, timeout, retries, result check
    faults.py       FAULTS: make tools fail on purpose
    tools.py        the four tools and their data shapes
    mcp_client.py   the connection to the MCP server that serves search_docs and get_document
    chat.py         a conversation with memory (make chat); session.py and memory.py keep it
"""

import argparse
import asyncio
import contextlib
import json
import time
import uuid

import anthropic

from ..ingest.fetch import ROOT
from ..observability.observer import Observer
from .agent_loop import LIMITS, run_agent
from .fallback import model_error, with_fallback
from .guards import Guard
from .llm import MODEL
from .mcp_client import McpTools, default_target, merge
from .prompts import SYSTEM, TOOLS, load_tool_specs, system_prompt
from .tool_runner import make_runner
from .tools import SIDE_EFFECTS, Corpus, Reports, make_tools

TRACES = ROOT / "evals" / "runs" / "agent_traces"


async def ask_person(name, args):
    """The confirm() of the guard: show the side effect and ask y/N in the terminal. input() waits for
    the keyboard, so it runs in a thread and the event loop keeps serving the MCP connection meanwhile."""
    print(f"\n  The agent wants to run {name}({json.dumps(args, ensure_ascii=False)[:300]})")
    answer = await asyncio.to_thread(input, "  Allow? [y/N] ")
    return answer.strip().lower() in ("y", "yes", "т", "так")


def show(trace, guard=None):
    """Print every tool call with its status, the answer, and the totals of the run. guard: the Guard of the
    request, to show the answer with the user's own data in place of the placeholders."""
    for c in trace["tool_calls"]:
        extra = f" ({c['attempts']} attempts)" if c["attempts"] > 1 else ""
        print(f"  step {c['step']}: {c['name']}({json.dumps(c['input'], ensure_ascii=False)[:120]})"
              f" -> {c['status']}{extra}: {c['result'][:140]}")
    answer = guard.unmask(trace["answer"]) if guard else trace["answer"]
    print(f"\n{answer or '(no answer)'}")
    if trace["fallback"]:
        print(f"\n  ! the main model did not answer ({trace['fallback']['reason']}): this is the backup, "
              f"{trace['fallback']['model']}; check the sources")
    if any(c.get("degraded") for c in trace["tool_calls"]):
        print("\n  ! the search ran without vectors and may have missed a source")
    print(f"\n  stop {trace['stop']} | {len(trace['steps'])} model calls | {len(trace['tool_calls'])} tool calls | "
          f"{trace['tokens_in'] + trace['tokens_out']} tokens | ${trace['usd']:.4f} | {trace['seconds']} s")


def parse_args(argv=None):
    """The command line options of one question."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--system", default=SYSTEM)
    parser.add_argument("--tools", default=TOOLS)
    parser.add_argument("--autonomy", default="confirm", choices=["read_only", "confirm", "auto"])
    parser.add_argument("--max-steps", type=int, default=LIMITS["max_steps"])
    parser.add_argument("--max-usd", type=float, default=LIMITS["max_usd"])
    parser.add_argument("--conversation", default=None, help="idempotency scope of save_report")
    parser.add_argument("--no-mcp", action="store_true", help="search in this process instead of the MCP server")
    parser.add_argument("--groups", default="public", help="access groups of this client on a subprocess MCP server")
    return parser.parse_args(argv)


async def ask(args):
    """Build the agent, answer args.question and return (trace, limits, guard)."""
    llm = with_fallback(args.model)
    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(llm.close)
        corpus = Corpus()
        specs = load_tool_specs(args.tools)
        if args.autonomy == "read_only":
            specs = [s for s in specs if s["name"] not in SIDE_EFFECTS]
        tools = make_tools(corpus, Reports(conversation=args.conversation or uuid.uuid4().hex[:8]))
        specs = [s for s in specs if s["name"] in tools]  # remember needs a memory: make chat
        if args.no_mcp:
            corpus.search  # noqa: B018 - load the index and the reranker before the clock starts
        else:  # search_docs and get_document go to the MCP server of this client's groups
            mcp = await stack.enter_async_context(McpTools(default_target(tuple(args.groups.split(",")))))
            specs, tools = merge(specs, tools, mcp)
        guard = Guard()
        question = guard.mask(args.question)
        runner = make_runner(tools, args.autonomy, ask_person, user_text=lambda: question)
        limits = {**LIMITS, "max_steps": args.max_steps, "max_usd": args.max_usd}
        observer = Observer.from_env()  # a Langfuse trace if its keys are set; no metrics without Redis
        stack.push_async_callback(observer.close)
        async with observer.request(uuid.uuid4().hex, question, "cli", "ask-agent", guard) as watch:
            trace = await run_agent(watch.llm(llm), question, specs, watch.tools(runner), system_prompt(args.system),
                                    limits, on_event=watch.events(), guard=guard)
            watch.done(trace)
    return trace, limits, guard


def main(argv=None):
    """Read the arguments, answer the question in an event loop, print it and save the trace."""
    args = parse_args(argv)
    try:
        trace, limits, guard = asyncio.run(ask(args))
    except anthropic.APIError as e:
        print(f"\n  no answer: {model_error(e)}")
        return 1
    show(trace, guard)
    TRACES.mkdir(parents=True, exist_ok=True)
    path = TRACES / f"ask-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"system": args.system, "tools": args.tools, "autonomy": args.autonomy,
                                "limits": limits, **trace}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  trace: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
