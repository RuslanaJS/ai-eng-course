"""One trace per agent request in Langfuse (Cloud, EU region): the model calls, the tool calls, the critic and
the guard decisions, each with its time, and the tokens and the cost of every model call.

How it is hooked in: nothing in agent_loop.py knows about tracing. A RequestTrace wraps what the loop is given:

    request.llm(llm)            the model: every chat() becomes a "generation" (tokens, cost, time to first token)
    request.tools(run_tool)     the tools: every call becomes a "tool" or "retriever" observation
    request.events(on_event)    the loop's events: the critic, a limit, show_widget and skipped calls
    request.finish(...)         the root: the answer, the stop reason, the remaining guard decisions

What leaves the process:
    - the question, the model's text and the tool arguments with placeholders instead of personal data: the
      input rail (agent/guards.py) masked them before the model saw them
    - of a search result only the refs and the text lengths, never the text: the NBP reports may not be
      redistributed, and Langfuse is somebody else's server
    - the client as a hash of its key name (client_id()), not the name
    mask_spans() runs the same personal data patterns once more on everything that is exported, so a value that
    missed the first mask is still caught. If it raised, Langfuse would silently drop the whole batch, so on an
    error it removes the content of that span and keeps the rest.

Without LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY there is no client: the wrappers still count tokens, cost
and time (the metrics and the spend alert need them) and nothing is sent. Tests and CI run this way, or with an
exporter in memory. A failure of the tracing never breaks a request: it is logged and the request goes on. The
SDK sends in a background thread, so a request does not wait for Langfuse.

Who uses it: observability/observer.py creates the client (make_client) and a RequestTrace per request; the
wrappers are used by api/agent_service.py, agent/cli.py and agent/session.py.
"""

import hashlib
import json
import logging
import os
import time
from datetime import UTC, datetime, timedelta

from langfuse import Langfuse, propagate_attributes
from langfuse.span_filter import is_langfuse_span
from langfuse.types import MaskOtelSpansResult, OtelSpanPatch
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider

from ..agent.guards import Guard
from ..agent.llm import CACHE_READ, CACHE_WRITE, PRICE, usd
from ..widgets.spec import TOOL as WIDGET_TOOL

log = logging.getLogger("propdoc.observability")
CONTENT = ("langfuse.observation.input", "langfuse.observation.output", "langfuse.observation.metadata",
           "langfuse.observation.status_message", "langfuse.trace.metadata")  # attributes that may hold text
MAX_TEXT = 4000  # characters of one text in a trace
WARN = "WARNING"


def client_id(name):
    """The client as Langfuse sees it: a short hash of the key name. The names stay in our logs and /metrics."""
    return "client-" + hashlib.sha256(name.encode()).hexdigest()[:8]


def mask_text(value):
    """One exported attribute with personal data replaced by placeholders. An attribute that was valid JSON
    stays valid JSON (a bare number replaced by a placeholder would not be), else Langfuse cannot show it."""
    masked = Guard().mask(value)
    if masked == value:
        return value
    try:
        json.loads(value)
    except ValueError:
        return masked
    try:
        json.loads(masked)
        return masked
    except ValueError:
        return json.dumps(masked, ensure_ascii=False)


def mask_spans(*, params):
    """The SDK's mask_otel_spans hook, called with every batch before it is sent: personal data in the text
    attributes becomes placeholders. A span that cannot be checked loses its content but is still sent."""
    patches = {}
    for span_id, span in params.spans.items():
        content = {k: v for k, v in span.attributes.items() if isinstance(v, str) and k.startswith(CONTENT)}
        try:
            changed = {k: m for k, v in content.items() if (m := mask_text(v)) != v}
            if changed:
                patches[span_id] = OtelSpanPatch(set_attributes=changed)
        except Exception as e:  # noqa: BLE001 - an exception here would drop the whole batch
            log.warning("trace mask failed (%s): the content of one span is removed", type(e).__name__)
            patches[span_id] = OtelSpanPatch(delete_attributes=tuple(content))
    return MaskOtelSpansResult(span_patches=patches)


def make_client(**options):
    """The Langfuse client, or None when its keys are not set. The keys and LANGFUSE_BASE_URL (default: the EU
    region) come from the environment. It gets its own OpenTelemetry provider and exports only its own spans,
    so nothing another library records can leave with them. options: for tests (span_exporter)."""
    if not options and not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None
    return Langfuse(mask_otel_spans=mask_spans, should_export_span=is_langfuse_span,
                    tracer_provider=TracerProvider(resource=Resource.create({"service.name": "propdoc"})), **options)


def usage_details(reply):
    """The tokens of one model call by kind. Langfuse adds the kinds up, so "input" is only the uncached part."""
    write, read = getattr(reply, "cache_write", 0), getattr(reply, "cache_read", 0)
    return {"input": reply.tokens_in - write - read, "cache_creation_input_tokens": write,
            "cache_read_input_tokens": read, "output": reply.tokens_out}


def cost_details(model, usage):
    """The USD of one model call by kind of token, with our own prices (agent/llm.py), so that the cost in
    Langfuse equals the cost in the answer, the budget and the alert. "total" is sent too: without it Langfuse
    Cloud kept the parts but left the total cost of the call empty (checked on 2026-12-15)."""
    price_in, price_out = PRICE.get(model, (0.0, 0.0))
    per_million = {"input": price_in, "cache_creation_input_tokens": price_in * CACHE_WRITE,
                   "cache_read_input_tokens": price_in * CACHE_READ, "output": price_out}
    parts = {kind: tokens * per_million[kind] / 1e6 for kind, tokens in usage.items()}
    return {**parts, "total": sum(parts.values())}


def describe_message(message):
    """The newest message of a model call, without the text of tool results: only how long each one is."""
    content = message["content"]
    if isinstance(content, str):
        return content[:MAX_TEXT]
    return [{"type": b["type"], "text": b["text"][:MAX_TEXT]} if b["type"] == "text"
            else {"type": b["type"], "chars": len(str(b.get("content", "")))} for b in content]


def describe_args(name, args):
    """The arguments of a tool call; of a report only its title, sources and length."""
    if name == "save_report" and isinstance(args, dict):
        return {"title": args.get("title"), "sources": args.get("sources"), "body_chars": len(str(args.get("body", "")))}
    return args


def describe_result(rec):
    """What a trace keeps of a tool result: refs and lengths of a search, refs of price rows, the number of a
    calculation; of anything else only the length."""
    if rec["status"] != "ok":
        return {"error": str(rec.get("error") or rec["result"])[:500]}
    try:
        data = json.loads(rec["result"])
    except ValueError:
        data = {}
    if rec["name"] == "search_docs":
        return {"hits": [{"ref": h["ref"], "chars": len(h["text"])} for h in data.get("results", [])]}
    if rec["name"] == "price_stats":
        return {"rows": [r["ref"] for r in data.get("rows", [])], "missing": [m["ref"] for m in data.get("missing", [])]}
    if rec["name"] == "calculate":
        return {"result": data.get("result")}
    if rec["name"] == "get_document":
        return {k: data.get(k) for k in ("doc_id", "version", "status")}
    return {"chars": len(rec["result"])}


def quiet(method):
    """Decorator: an error of the tracing itself is logged (its type only) and never reaches the request."""
    def safe(*args, **kwargs):
        """The method, or None if it failed."""
        try:
            return method(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            log.warning("tracing failed in %s: %s", method.__name__, type(e).__name__)
            return None
    return safe


class TracedLLM:
    """The model client with every chat() recorded; everything else (model, close) is the client's own."""

    def __init__(self, llm, request):
        """llm: agent.llm.Claude or a fake; request: the RequestTrace that records the calls."""
        self.wrapped, self.request = llm, request

    def __getattr__(self, name):
        """Attributes that are not here (model, close) come from the wrapped client."""
        return getattr(self.wrapped, name)

    async def chat(self, system, messages, tools, final=False, **kwargs):
        """One model call: started before, ended after it with its tokens, cost and time to first token."""
        request, model = self.request, getattr(self.wrapped, "model", "?")
        request.flush_guards()
        span = request.open("model-final" if final else "model", "generation", model=model,
                            input={"messages": len(messages), "last": describe_message(messages[-1])},
                            model_parameters={"temperature": 0})
        started = datetime.now(UTC)
        try:
            reply = await self.wrapped.chat(system, messages, tools, final=final, **kwargs)
        except BaseException as e:  # a cancelled call too: the span must end
            request.close(span, **failure(e))
            raise
        backup = getattr(reply, "fallback", None)  # the failure of the main model, if the backup answered
        model = getattr(reply, "model", None) or model
        request.count(model, reply)
        ttft = getattr(reply, "ttft_ms", None)
        usage = usage_details(reply)
        request.close(span, **({"model": model, "level": WARN, "status_message": f"backup model: {backup}"}
                               if backup else {}), usage_details=usage, cost_details=cost_details(model, usage),
                      output={"text": reply.text[:MAX_TEXT],
                              "tool_calls": [{"name": c["name"], "input": describe_args(c["name"], c["input"])}
                                             for c in reply.calls]},
                      metadata={"stop_reason": reply.stop_reason, "ttft_ms": ttft},
                      completion_start_time=started + timedelta(milliseconds=ttft) if ttft is not None else None)
        return reply


def failure(e):
    """The fields of an observation that ended with an exception: its type and HTTP status, never its text (an
    SDK error may quote the request)."""
    status = getattr(e, "status_code", None)
    cancelled = type(e).__name__ in ("CancelledError", "GeneratorExit")
    return {"level": WARN if cancelled else "ERROR",
            "status_message": f"{type(e).__name__}{f' {status}' if status else ''}"}


class RequestTrace:
    """What is recorded about one request. Without a Langfuse client only the counters are kept."""

    def __init__(self, client=None, trace_id=None, question="", user="", endpoint="", guard=None, metadata=None):
        """client: from make_client() or None; trace_id: 32 hex characters, the id the API returns, so the
        same id opens the trace in Langfuse; question: already masked; user: the client's key name;
        guard: the Guard of the request, its decisions from now on are recorded (for a new Guard: all);
        metadata: the versions the answer depends on (AgentService.fingerprint())."""
        self.client, self.guard = client, guard
        self.recorded = 0  # how many of the guard's decisions are already in the trace
        self.usd, self.tokens_in, self.tokens_out = 0.0, 0, 0
        self.started, self.ttft = time.perf_counter(), None
        self.attributes = {"user_id": client_id(user) if user else None, "trace_name": "agent-request",
                           "tags": [endpoint] if endpoint else None}
        self.root = None
        self.root = self.open("agent-request", "agent", input=question, metadata=metadata,
                              **({"trace_context": {"trace_id": trace_id}} if trace_id else {}))

    @quiet
    def open(self, name, kind, **fields):
        """Start one observation under the root (the root itself when there is none yet); None without a client."""
        if self.client is None:
            return None
        with propagate_attributes(**self.attributes):  # only around the call: no context crosses an await
            return (self.root or self.client).start_observation(name=name, as_type=kind, **fields)

    @quiet
    def close(self, span, **fields):
        """Add the result to an observation and end it."""
        if span is not None:
            span.update(**fields)
            span.end()

    def mark(self, name, kind, **fields):
        """An observation without a duration of its own: a decision, a limit."""
        self.close(self.open(name, kind, **fields))

    def count(self, model, reply):
        """Add the tokens and the cost of one model call. Counted call by call, so a request that fails or is
        abandoned half way still reports what it had spent."""
        self.tokens_in += reply.tokens_in
        self.tokens_out += reply.tokens_out
        self.usd += usd(model, reply.tokens_in, reply.tokens_out, getattr(reply, "cache_write", 0),
                        getattr(reply, "cache_read", 0))

    def flush_guards(self):
        """Record the guard's new decisions: rail, decision and rule, never the value that was found."""
        if self.guard is None:
            return
        for d in self.guard.decisions[self.recorded:]:
            self.mark(f"guard-{d['rail']}", "guardrail", output=d,
                      level="DEFAULT" if d["decision"] in ("passed", "masked") else WARN)
        self.recorded = len(self.guard.decisions)

    def llm(self, llm):
        """The model client to give to run_agent()."""
        return TracedLLM(llm, self)

    def tools(self, run_tool):
        """The run_tool function to give to run_agent()."""
        async def traced(name, args):
            """One tool call with its status, attempts, search stages and what it returned (described)."""
            span = self.open(name, "retriever" if name == "search_docs" else "tool", input=describe_args(name, args))
            try:
                rec = await run_tool(name, args)
            except BaseException as e:
                self.close(span, **failure(e))
                raise
            self.close_tool(span, rec)
            return rec
        return traced

    @quiet
    def close_tool(self, span, rec):
        """End a tool observation from tool_runner's record; a retrieval rail decision gets its own one."""
        ok = rec["status"] == "ok"
        stages = {"stages_ms": rec["stages_ms"]} if rec.get("stages_ms") else {}
        self.close(span, output=describe_result(rec), level="DEFAULT" if ok else WARN,
                   status_message=None if ok else rec["status"],
                   metadata={"status": rec["status"], "attempts": rec["attempts"], "ms": rec["ms"], **stages})
        if rec.get("guard"):
            self.mark("guard-retrieval", "guardrail", output=rec["guard"], level=WARN)

    def events(self, on_event=None):
        """The on_event function to give to run_agent(): records what only the loop knows (a rejected answer, a
        limit, show_widget, a skipped call, the time to the first text), then passes the event on."""
        async def traced(event):
            """Record one event of the loop and hand it to the real listener."""
            kind = event["type"]
            if kind == "token" and self.ttft is None:
                self.ttft = round(time.perf_counter() - self.started, 3)
            elif kind == "critic":
                self.mark("critic", "evaluator", output={"verdict": "rejected", "reason": event["reason"]}, level=WARN)
            elif kind == "limit":
                self.mark("limit", "span", output=event["reason"], level=WARN)
            elif kind == "tool" and (event["name"] == WIDGET_TOOL or event["status"] == "skipped"):
                self.mark(event["name"], "tool", output={"status": event["status"]}, metadata={"ms": event["ms"]},
                          level="DEFAULT" if event["status"] == "ok" else WARN)
            if on_event is not None:
                await on_event(event)
        return traced

    def finish(self, trace=None, error=None, cached=None):
        """End the root with one of: the agent's trace, an exception, or the answer found in the cache."""
        self.flush_guards()
        if error is not None:
            self.close(self.root, **failure(error), metadata={"outcome": "error", "usd": round(self.usd, 6)})
        elif cached is not None:
            self.close(self.root, output=cached[:MAX_TEXT], metadata={"outcome": "cached", "usd": 0.0})
        elif trace is not None:
            if trace["stop"] == "answer" and not trace["critic"]:
                self.mark("critic", "evaluator", output={"verdict": "passed"})
            plain = trace["stop"] == "answer"
            self.close(self.root, output=(trace["answer"] or "")[:MAX_TEXT], level="DEFAULT" if plain else WARN,
                       status_message=None if plain else trace["stop"],
                       metadata={"stop": trace["stop"], "partial": trace["partial"], "usd": round(trace["usd"], 6),
                                 "steps": len(trace["steps"]), "critic_retries": len(trace["critic"]),
                                 "ttft_s": self.ttft, "timing": trace.get("timing")})
        else:
            self.close(self.root)
