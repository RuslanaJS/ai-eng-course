"""The command line entry point: ask the agent one question in the terminal.

    make ask-agent Q="Czy obywatel Ukrainy potrzebuje zezwolenia na zakup mieszkania?"
    uv run python -m propdoc.agent.cli "..." --autonomy read_only    # side effects are blocked
    FAULTS=503@search_docs make ask-agent Q="..."                    # the search service is down
    uv run python -m propdoc.agent.cli "..." --no-mcp                 # search in this process, not over MCP

What happens: main() builds everything once (tools, guard, model, prompts) and starts the PropDoc MCP
server (mcp_server/server.py) as a subprocess: search_docs and get_document are called on it,
calls agent_loop.run_agent(), prints the steps and the answer, and writes the full trace to
evals/runs/agent_traces/ask-<time>.json. When the agent wants a side effect (save_report),
ask_person() asks you in the terminal before anything is written.

How the agent files fit together:
    cli.py          builds and wires everything (this file)
    agent_loop.py   the loop: model -> tools -> model, limits, trace
    llm.py          one request to the Claude API
    prompts.py      system prompt and tool specs from prompts/
    tool_runner.py  one tool call: validation, guard, timeout, retries, result check
    faults.py       FAULTS: make tools fail on purpose
    tools.py        the four tools and their data shapes
    mcp_client.py   the connection to the MCP server that serves search_docs and get_document
    chat.py         a conversation with memory (make chat); session.py and memory.py keep it
"""

import argparse
import contextlib
import json
import time
import uuid

from ..ingest.fetch import ROOT
from .agent_loop import LIMITS, run_agent
from .llm import MODEL, Claude
from .mcp_client import McpTools, merge, server_params
from .prompts import SYSTEM, TOOLS, load_tool_specs, system_prompt
from .tool_runner import make_runner
from .tools import SIDE_EFFECTS, Corpus, Reports, make_tools

TRACES = ROOT / "evals" / "runs" / "agent_traces"


def ask_person(name, args):
    """The confirm() of the guard: show the side effect and ask y/N in the terminal."""
    print(f"\n  The agent wants to run {name}({json.dumps(args, ensure_ascii=False)[:300]})")
    return input("  Allow? [y/N] ").strip().lower() in ("y", "yes", "т", "так")


def show(trace):
    """Print every tool call with its status, the answer, and the totals of the run."""
    for c in trace["tool_calls"]:
        extra = f" ({c['attempts']} attempts)" if c["attempts"] > 1 else ""
        print(f"  step {c['step']}: {c['name']}({json.dumps(c['input'], ensure_ascii=False)[:120]})"
              f" -> {c['status']}{extra}: {c['result'][:140]}")
    print(f"\n{trace['answer'] or '(no answer)'}")
    print(f"\n  stop {trace['stop']} | {len(trace['steps'])} model calls | {len(trace['tool_calls'])} tool calls | "
          f"{trace['tokens_in'] + trace['tokens_out']} tokens | ${trace['usd']:.4f} | {trace['seconds']} s")


def main(argv=None):
    """Read the arguments, build the agent, answer the question, print it and save the trace."""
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
    parser.add_argument("--groups", default="public", help="access groups of this client on the MCP server")
    args = parser.parse_args(argv)

    with contextlib.ExitStack() as stack:
        corpus = Corpus()
        specs = load_tool_specs(args.tools)
        if args.autonomy == "read_only":
            specs = [s for s in specs if s["name"] not in SIDE_EFFECTS]
        tools = make_tools(corpus, Reports(conversation=args.conversation or uuid.uuid4().hex[:8]))
        specs = [s for s in specs if s["name"] in tools]  # remember needs a memory: make chat
        if args.no_mcp:
            corpus.search  # noqa: B018 - load the index and the reranker before the clock starts
        else:  # search_docs and get_document go to the MCP server, started here for this client's groups
            mcp = stack.enter_context(McpTools(server_params(tuple(args.groups.split(",")))))
            specs, tools = merge(specs, tools, mcp)
        runner = make_runner(tools, args.autonomy, ask_person, user_text=lambda: args.question)
        limits = {**LIMITS, "max_steps": args.max_steps, "max_usd": args.max_usd}
        trace = run_agent(Claude(args.model), args.question, specs, runner, system_prompt(args.system), limits)
    show(trace)
    TRACES.mkdir(parents=True, exist_ok=True)
    path = TRACES / f"ask-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"system": args.system, "tools": args.tools, "autonomy": args.autonomy,
                                "limits": limits, **trace}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  trace: {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
