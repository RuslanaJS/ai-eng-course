"""The HW3 agent as a long-lived service: built once when the API starts, used by every request.

    service = await AgentService.start(stack)      # in the API's lifespan: one model client, one MCP connection
    trace = await service.answer("Czy ...?")        # one question, as `make ask-agent` would answer it
    trace = await service.answer(q, on_event=send)  # the same, with events for a stream (see agent_loop)

What is shared between requests: the AsyncAnthropic client (its connections are reused; behind the main model stands a
backup, agent/fallback.py) and the MCP connection (search_docs, get_document on the PropDoc MCP server; PROPDOC_MCP_URL in docker compose).
What is new for every request: the tool runner (its fault counters, its guard) and the system prompt (it
carries today's date).

What the API agent may do: search, read the catalogue and the price table, calculate, show a widget, and
propose save_report. A side effect never runs inside a request: with propose (from api/actions.py) the guard
stores it as a pending action that the client approves with a separate request; without propose (the
background jobs) the runner is read_only and refuses it. remember is not offered.

Who uses it: api/app.py builds it in the lifespan and api/deps.py hands it to the endpoints; tests replace
it with a fake through app.dependency_overrides.
"""

import functools
import hashlib
import os

from ..agent.agent_loop import LIMITS, REF, run_agent
from ..agent.fallback import make_client, with_fallback
from ..agent.faults import Faults
from ..agent.llm import MODEL
from ..agent.mcp_client import McpTools, merge
from ..agent.prompts import SYSTEM, TOOLS, load_tool_specs, system_prompt
from ..agent.tool_runner import make_runner
from ..agent.tools import calculate
from ..ingest.fetch import ROOT
from ..observability.observer import Watch
from ..widgets.spec import TOOL as WIDGET_TOOL
from .schemas import AgentOut, ToolCallOut

REMOTE = ("search_docs", "get_document", "price_stats")  # served by the MCP server
LOCAL = {"calculate": calculate, WIDGET_TOOL: None,  # run in this process (show_widget by the agent loop)
         "save_report": None}  # never run by the runner: the guard stores it as a pending action (api/actions.py)


CHUNK_FILES = ("chunks.jsonl", "chunks_local.jsonl")  # what the search reads, when present


@functools.cache
def corpus_version():
    """A short hash of the chunk files the search reads: a re-built corpus gets a new version, and the
    cached answers of the old one stop matching. Computed once per process."""
    digest = hashlib.sha256()
    for name in CHUNK_FILES:
        path = ROOT / "data" / "processed" / name
        if path.exists():
            digest.update(name.encode() + path.read_bytes())
    return digest.hexdigest()[:16]


def no_person(name, args):
    """The confirm() of the API runner: nobody is asked yet, so the answer is always no."""
    return False


def to_answer(trace, trace_id):
    """The API answer (schemas.AgentOut) from the agent's trace. Its model is the one that wrote the answer;
    degraded names what stood in for a service that was down."""
    sources = list(dict.fromkeys(REF.findall(trace["answer"] or "")))
    tools = [ToolCallOut(name=c["name"], status=c["status"], ms=c["ms"]) for c in trace["tool_calls"]]
    pending = trace.get("pending_actions") or []
    degraded = ["backup_model"] * bool(trace["fallback"])
    degraded += ["search_without_vectors"] * any(c.get("degraded") for c in trace["tool_calls"])
    return AgentOut(answer=trace["answer"], sources=sources, stop=trace["stop"], partial=trace["partial"],
                    tools=tools, widget=trace.get("widget"), pending_action=pending[-1] if pending else None,
                    model=trace["steps"][-1]["model"] if trace["steps"] else trace["model"],
                    degraded=degraded, usd=round(trace["usd"], 6), seconds=trace["seconds"],
                    cached=False, trace_id=trace_id)


class AgentService:
    """The agent with everything it needs between requests."""

    def __init__(self, llm, specs, tools, system=SYSTEM, limits=None, tool_version=TOOLS):
        """llm: agent.fallback.FallbackLLM, agent.llm.Claude or a fake; specs: tool specs for the model; tools: {name: function};
        system: the name of the system prompt version; limits: overrides of agent_loop.LIMITS;
        tool_version: the version of the tool descriptions (for the cache key)."""
        self.llm, self.specs, self.tools = llm, specs, tools
        self.system, self.limits, self.tool_version = system, {**LIMITS, **(limits or {})}, tool_version

    def fingerprint(self):
        """Everything an answer depends on besides the question, for the cache key (api/cache.py): the
        model, the prompt versions, the corpus version and the access groups of the MCP server."""
        return {"model": self.llm.model, "system": self.system, "tools": self.tool_version,
                "corpus": corpus_version(), "groups": os.getenv("PROPDOC_GROUPS", "public")}

    @classmethod
    async def start(cls, stack, model=MODEL, mcp_target=None):
        """Create the shared model client and connect to the MCP server; both are closed by `stack`
        (a contextlib.AsyncExitStack that the API's lifespan closes on shutdown)."""
        client = make_client()
        stack.push_async_callback(client.close)
        mcp = await stack.enter_async_context(McpTools(mcp_target))
        specs = load_tool_specs(TOOLS, names=[*REMOTE, *LOCAL])
        specs, tools = merge(specs, {**dict.fromkeys(REMOTE), **LOCAL}, mcp)
        return cls(with_fallback(model, client), specs, tools)

    async def answer(self, question, on_event=None, max_usd=None, propose=None, guard=None, watch=None):
        """Answer one question and return the agent's trace. max_usd: what this request may cost at most
        (the money reserved from the client's daily budget), if less than the agent's own limit.
        propose: an async function(name, args) that stores a side effect for approval (actions.propose_for);
        without it side effects are refused (read_only).
        guard: the guards.Guard of the request (holds the placeholders of personal data; a new one if None).
        watch: the observer.Watch of the request: the model, the tools and the events go through it, so every
        step lands in the trace (None: not observed).
        Errors of the model API (anthropic.APIError) are not caught here: the endpoint turns them into an
        answer for the client."""
        limits = {**self.limits, "max_usd": min(self.limits["max_usd"], max_usd or self.limits["max_usd"])}
        autonomy, confirm = ("propose", propose) if propose else ("read_only", no_person)
        runner = make_runner(self.tools, autonomy, confirm, Faults.from_env(), user_text=lambda: question)
        watch = watch or Watch()
        return await run_agent(watch.llm(self.llm), question, self.specs, watch.tools(runner),
                               system_prompt(self.system), limits, on_event=watch.events(on_event), guard=guard)
