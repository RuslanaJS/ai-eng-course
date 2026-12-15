"""A conversation with the agent in the terminal, with long-term memory and feedback.

    make chat                          # as user "me"; memory in data/memory.sqlite3
    make chat ARGS="--user anna"       # another user, with their own memory

Commands inside the chat:
    /new                end this session (one line about it goes to memory) and start a new one
    /up                 the last answer was good
    /down <comment>     the last answer was not good; the comment becomes a rule for the next answers
    /memory             show what the agent remembers about you
    /forget             delete everything the agent remembers about you
    /quit               leave

What happens: main() runs converse() in an event loop. converse() starts the MCP server (or connects to
PROPDOC_MCP_URL) and builds the tools as agent/cli.py does, adds the remember
tool for this user, and passes every question to session.Session, which puts the memory into the system
prompt and keeps the conversation within its budget. A thumbs-down with a comment is also appended to
evals/feedback_candidates.jsonl, so that it can be reviewed and turned into a task of the eval set.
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
from .cli import ask_person, show
from .fallback import model_error, with_fallback
from .llm import MODEL
from .mcp_client import McpTools, merge
from .memory import DB_PATH, MemoryStore
from .prompts import SYSTEM, TOOLS, load_tool_specs, system_prompt
from .session import Session
from .tool_runner import make_runner
from .tools import Corpus, Reports, make_tools

CANDIDATES = ROOT / "evals" / "feedback_candidates.jsonl"


def save_candidate(trace, comment, path=CANDIDATES):
    """Append a thumbs-down to the list of candidate eval tasks: the question, the answer, the comment."""
    row = {"at": time.strftime("%Y-%m-%dT%H:%M:%S"), "question": trace["question"], "answer": trace["answer"],
           "comment": comment, "tools": [c["name"] for c in trace["tool_calls"]]}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


async def converse(args, store):
    """Build the agent once, then answer questions and commands until /quit or the end of input."""
    llm = with_fallback(args.model)
    async with contextlib.AsyncExitStack() as stack:
        stack.push_async_callback(llm.close)
        corpus = Corpus()
        tools = make_tools(corpus, Reports(conversation=uuid.uuid4().hex[:8]), store, args.user)
        specs = [s for s in load_tool_specs(TOOLS) if s["name"] in tools]
        if args.no_mcp:
            corpus.search  # noqa: B018 - load the index before the first question
        else:
            specs, tools = merge(specs, tools, await stack.enter_async_context(McpTools()))
        observer = Observer.from_env()  # a Langfuse trace per question if its keys are set
        stack.push_async_callback(observer.close)
        session = Session(args.user, store, llm, specs, system_prompt(SYSTEM),
                          lambda said: make_runner(tools, "confirm", ask_person, user_text=lambda: said),
                          observer=observer)
        print(f"PropDoc chat, user {args.user}, session {session.number}. /new /up /down <comment> /memory "
              "/forget /quit")
        while True:
            try:
                line = (await asyncio.to_thread(input, "\n> ")).strip()
            except EOFError:
                break
            if not line:
                continue
            if line == "/quit":
                break
            if line == "/new":
                session.end_session()
                print(f"  session {session.number} started; the previous one is in memory")
            elif line == "/memory":
                print(json.dumps({"facts": store.profile(args.user), "rules": store.rules(args.user),
                                  "sessions": store.episodes(args.user)}, ensure_ascii=False, indent=1))
            elif line == "/forget":
                store.forget(args.user)
                print("  everything about you is deleted")
            elif line == "/up" or line.startswith("/down"):
                comment = line[len("/down"):].strip() if line.startswith("/down") else ""
                stored = session.feedback("up" if line == "/up" else "down", comment)
                if stored and session.traces:
                    save_candidate(session.traces[-1], comment)
                print("  noted, the next answers will follow it" if stored else "  thanks, noted")
            else:
                try:
                    show(await session.ask(line), session.guard)
                except anthropic.APIError as e:  # the conversation goes on: the question can be asked again
                    print(f"\n  no answer: {model_error(e)}")
        session.end_session()


def main(argv=None):
    """Read the arguments, then run the conversation in an event loop."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--user", default="me")
    parser.add_argument("--memory", default=str(DB_PATH), help="SQLite file of the long-term memory")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--no-mcp", action="store_true")
    args = parser.parse_args(argv)
    store = MemoryStore(args.memory)
    try:
        asyncio.run(converse(args, store))
    finally:
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
