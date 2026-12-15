"""The agent loop: ask the model, run the tools it asks for, give it the results, repeat until it answers.

One request goes like this:

    question -> model -> tool calls? --yes--> run each tool (tool_runner) -> results back to model -> ...
                                     --no---> the answer (stop = "answer")

Before every model call check_limits() looks at steps, tokens, dollars, time and repeated calls.
Before an answer is returned, critic() checks its citations (a ref no tool returned, or no ref at all after
a search) and numbers.check_numbers() its percentages and amounts (one that no tool returned, or one the model
took from its own search query). Any of them sends the answer back to the model once with the reasons (recorded
in trace["critic"]).
When a limit is hit, the loop makes one last model call with tools forbidden, so the user gets a
partial answer from what was found; the trace records which limit stopped it (stop = "max_usd: ...").
The final answer is budgeted in advance: a step that asks for many tool calls at once has the calls
that would not leave room for it skipped (status "skipped").

on_event (optional, async) hears the request as it happens, for a streaming API: {"type": "step"} before
each model call, {"type": "token", "text"} for every piece of text the model writes, {"type": "tool"} after
each tool call (name, status, time), {"type": "restart"} when the main model failed in the middle of its text
and the backup starts again (the listener drops the text of this step), {"type": "widget", "widget"} when show_widget made a widget,
{"type": "critic"} when an answer is sent back, {"type": "limit"} when a limit stops the loop. Text streamed in a step that ends in tool calls, or that the critic sends back, is
not the answer: the answer is only trace["answer"] at the end.

show_widget is not run by tool_runner: it needs the price_stats results of this request, which only the trace
has, so the loop runs it itself (widget_call) and keeps the last widget in trace["widget"].

Guardrails (guards.py): before the first model call the input rail masks personal data in the question and
refuses a direct prompt injection without calling the model (stop = "blocked: input"); after the answer the
output rail cleans it. The decisions are in trace["guards"]; the trace keeps only placeholders.

The trace (a dict) records everything: every model step with its tokens (prompt cache reads and writes
included), time and time to first token, every tool call with its status, result and time, the answer, the
widget, the stop reason, the cost and the time. trace["ttft"] is the seconds until the first text reached
the listener; trace["fallback"] is the backup model and the reason if it wrote any step (fallback.py);
trace["timing"] splits the wall time into stages (timing()). Evals and bench.py read it later.

Who uses it: agent/cli.py and session.py await run_agent() once per question. It does not know which tools
exist or how they are guarded: it only gets an async run_tool(name, args) function from
tool_runner.make_runner(). run_agent() is a coroutine: the model and the tools are awaited, so a server
can run many questions at once in one process.
"""

import json
import re
import time
from collections import Counter

from pydantic import ValidationError

from ..widgets.spec import TOOL as WIDGET_TOOL
from ..widgets.spec import WidgetArgs, build
from .guards import MASK_NOTE, PLACEHOLDER, Guard
from .llm import FINAL_TOKENS, MAX_TOKENS, usd
from .numbers import check_numbers

LIMITS = {"max_steps": 8,  # model calls before the final one
          "max_tokens": 60_000,  # input + output tokens of the whole request
          "max_usd": 0.15,  # cost of the whole request: set for Sonnet 4.6; use 0.05 for Haiku 4.5 (a third)
          "max_seconds": 120,  # wall time of the whole request
          "max_repeats": 2}  # the same tool with the same arguments
CHARS_PER_TOKEN = 3  # a cautious estimate for Polish text and JSON, so the projection errs on the high side
CRITIC_RETRIES = 1  # how many times an answer may be sent back for its citations
CRITIC_NOTE = ("(Automatic check of your answer by the application, not a message from the user. Write the "
               "corrected answer for the user only, without mentioning this check.)")
REF = re.compile(r"\bD\d{3}#\d+|\bGUS:[^\s:\]]+:\d{4}-Q[1-4]:(?:all|primary|secondary)")  # a document or a price
SKIPPED = "NOT RUN: running {name} would leave no budget for the answer. Answer with what you already have."
FINAL = ("Stop here: {reason}. Do not call tools. Answer now from what the tool results above contain, "
         "say that the answer is partial and what is missing.")


def pending_tokens(trace):
    """Estimated tokens of the tool results of the last step: they go into the next call's input."""
    step = len(trace["steps"])
    return sum(len(c["result"]) for c in trace["tool_calls"] if c["step"] == step) // CHARS_PER_TOKEN


def over_budget(trace, limits, pending, next_step=True):
    """The limit ("max_tokens" or "max_usd") that the rest of the request could pass, or None.

    Every call resends the whole history, so the next input is the last input, the last output and the
    `pending` tokens of new tool results. Counted ahead, in the worst case:
        next_step=True   one more step (a full MAX_TOKENS output) and then the final answer
        next_step=False  only the final answer (FINAL_TOKENS, the cap of the call after a limit)"""
    model = trace.get("model", "")
    last = trace["steps"][-1] if trace["steps"] else {"tokens_in": 0, "tokens_out": 0}
    next_in = last["tokens_in"] + last["tokens_out"] + pending
    tokens = cost = 0
    if next_step:
        tokens += next_in + MAX_TOKENS
        cost += usd(model, next_in, MAX_TOKENS)
        next_in += MAX_TOKENS
    tokens += next_in + FINAL_TOKENS
    cost += usd(model, next_in, FINAL_TOKENS)
    if trace["tokens_in"] + trace["tokens_out"] + tokens > limits["max_tokens"]:
        return "max_tokens"
    if trace["usd"] + cost > limits["max_usd"]:
        return "max_usd"
    return None


def check_limits(trace, limits, seconds):
    """The reason to stop now (a text starting with the limit's name), or None to go on.

    Tokens and dollars are checked ahead with over_budget(): the loop stops while the next step and the
    final answer still fit, so the request ends within the budget, not over it."""
    if len(trace["steps"]) >= limits["max_steps"]:
        return f"max_steps: {len(trace['steps'])} model calls"
    hit = over_budget(trace, limits, pending_tokens(trace))
    if hit == "max_tokens":
        tokens = trace["tokens_in"] + trace["tokens_out"]
        return f"max_tokens: {tokens} tokens spent, the next step and the answer would pass {limits['max_tokens']}"
    if hit == "max_usd":
        return f"max_usd: ${trace['usd']:.4f} spent, the next step and the answer would pass ${limits['max_usd']}"
    if seconds >= limits["max_seconds"]:
        return f"max_seconds: {seconds:.0f} s"
    calls = Counter((c["name"], json.dumps(c["input"], sort_keys=True)) for c in trace["tool_calls"])
    repeated = [name for (name, _), n in calls.items() if n > limits["max_repeats"]]
    if repeated:
        return f"max_repeats: {repeated[0]} called with the same arguments {limits['max_repeats'] + 1} times"
    return None


def critic(answer, seen, searched, with_data=None):
    """Check the citations of an answer before the user sees it, without a model. Returns None if it is
    fine, or a short instruction for one more try:
        - a ref that no tool returned in this conversation (made up, or remembered from an older turn)
        - the documents were searched and returned results with data, but the answer cites nothing.
    seen: every ref the tools returned; with_data: those that carry data (seen minus the price rows that
    price_stats lists as missing, "not available yet"); an answer that only says the data is missing needs
    no citation."""
    cited = set(REF.findall(answer or ""))
    unknown = sorted(cited - seen)
    if unknown:
        return (f"Your answer cites {', '.join(unknown)}, which no tool returned in this conversation. "
                "Cite only refs from the tool results above, or search again.")
    if searched and (seen if with_data is None else with_data) and not cited:
        return ("Your answer uses no citation although the search returned documents. If it relies on them, put "
                "the ref after every fact; if they do not contain the answer, say so plainly.")
    return None


def missing_refs(result):
    """The refs of the rows a price_stats result lists as missing (no data for that quarter)."""
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return set()
    return {m["ref"] for m in data.get("missing", []) if isinstance(m, dict) and m.get("ref")} \
        if isinstance(data, dict) else set()


def widget_call(raw, tool_calls):
    """Run show_widget: check the arguments, build the widget from this request's price_stats results.
    Returns (a record in tool_runner's shape, the widget as a dict or None). Errors go back to the model as
    text, as for any tool."""
    started = time.perf_counter()

    def record(status, text, error=None):
        """A trace record like tool_runner.execute() makes."""
        return {"name": WIDGET_TOOL, "args": raw, "attempts": 1, "status": status, "result": text, "error": error,
                "ms": round((time.perf_counter() - started) * 1000)}

    try:
        args = WidgetArgs.model_validate(raw if isinstance(raw, dict) else json.loads(raw or "{}"))
        widget = build(args, tool_calls).model_dump()
    except (ValidationError, ValueError) as e:
        detail = e.errors()[0]["msg"] if isinstance(e, ValidationError) else str(e)
        return record("error", f"ERROR: {WIDGET_TOOL}: {detail}. Fix it and call again, or answer without it.",
                      detail), None
    shown = f"shown to the user: a {widget['type']} widget with {len(widget['points'])} values from price_stats"
    return record("ok", json.dumps({"status": shown})), widget


async def run_agent(llm, question, specs, run_tool, system, limits=LIMITS, history=None, use_critic=True,
                    on_event=None, guard=None):
    """Answer one question and return its trace.

    llm: an object with an async chat() (llm.Claude, or a fake in tests); specs: from
    prompts.load_tool_specs(); run_tool(name, args): a coroutine that returns a tool_runner record;
    system: the system prompt; limits: overrides of LIMITS;
    history: earlier messages of the conversation (session.py keeps them within a budget);
    use_critic: check the answer's citations with critic() and its numbers with check_numbers() and send it
    back once if they are wrong;
    on_event: an async function that gets the events above (None: nothing is streamed);
    guard: a guards.Guard that holds the placeholders of personal data (a new one if None). The question,
    the trace and the answer keep the placeholders: the caller unmasks what it shows with guard.unmask()."""
    limits = {**LIMITS, **(limits or {})}
    guard = guard or Guard()
    first_decision = len(guard.decisions)
    question, refusal = guard.check_input(question)  # the input rail: personal data masked, injection refused
    note = f"\n\n{MASK_NOTE}" if PLACEHOLDER.search(question) else ""
    messages = list(history or []) + [{"role": "user", "content": question + note}]
    trace = {"question": question, "model": getattr(llm, "model", "?"), "answer": None, "stop": None,
             "partial": False, "steps": [], "tool_calls": [], "tokens_in": 0, "tokens_out": 0, "cache_write": 0,
             "cache_read": 0, "usd": 0.0, "critic": [], "widget": None, "ttft": None, "fallback": None}
    started = time.perf_counter()

    async def emit(event):
        """Pass one event to on_event, if there is a listener."""
        if on_event is not None:
            await on_event(event)

    async def on_text(text):
        """Stream one piece of the model's text as a token event; the first one sets trace["ttft"]. None means
        that the model failed and another one writes this step from the beginning (fallback.py)."""
        if text is None:
            await emit({"type": "restart", "step": len(trace["steps"]) + 1})
            return
        if trace["ttft"] is None:
            trace["ttft"] = round(time.perf_counter() - started, 2)
        await emit({"type": "token", "step": len(trace["steps"]) + 1, "text": text})

    async def call(final=False):
        """One model call: send the messages, count tokens and cost, record the step, keep the reply."""
        await emit({"type": "step", "step": len(trace["steps"]) + 1, "final": final})
        reply = await llm.chat(system, messages, specs, final=final,
                               **({"on_text": on_text} if on_event is not None else {}))
        write, read = getattr(reply, "cache_write", 0), getattr(reply, "cache_read", 0)
        trace["tokens_in"] += reply.tokens_in
        trace["tokens_out"] += reply.tokens_out
        trace["cache_write"] += write
        trace["cache_read"] += read
        answered_by = getattr(reply, "model", None) or trace["model"]
        if getattr(reply, "fallback", None):
            trace["fallback"] = {"model": answered_by, "reason": reply.fallback}
        trace["usd"] += usd(answered_by, reply.tokens_in, reply.tokens_out, write, read)
        trace["steps"].append({"text": reply.text, "calls": [{"name": c["name"], "input": c["input"]}
                                                             for c in reply.calls],
                               "stop_reason": reply.stop_reason, "final": final, "model": answered_by,
                               "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
                               "cache_write": write, "cache_read": read,
                               "ms": getattr(reply, "ms", 0), "ttft_ms": getattr(reply, "ttft_ms", None)})
        messages.append({"role": "assistant", "content": reply.blocks})
        return reply

    if refusal:  # a direct injection: no model call
        trace["answer"], trace["stop"] = refusal, "blocked: input"
    while not refusal:
        # a limit: one last call without tools, the answer is partial
        reason = check_limits(trace, limits, time.perf_counter() - started)
        if reason:
            trace["stop"], trace["partial"] = reason, True
            await emit({"type": "limit", "reason": reason})
            if messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
                messages[-1]["content"].append({"type": "text", "text": FINAL.format(reason=reason)})
            else:
                messages.append({"role": "user", "content": FINAL.format(reason=reason)})
            trace["answer"] = (await call(final=True)).text or None
            break
        # no tool calls: this is the answer
        reply = await call()
        if not reply.calls:
            ok = [c for c in trace["tool_calls"] if c["status"] == "ok"]
            seen = {r for c in ok for r in REF.findall(c["result"])}
            missing = {r for c in ok if c["name"] == "price_stats" for r in missing_refs(c["result"])}
            searched = any(c["name"] in ("search_docs", "price_stats") for c in ok)
            verdict = None
            if use_critic:
                said = [m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str)]
                found = [critic(reply.text, seen, searched, seen - missing),
                         check_numbers(reply.text, [*said, system], trace["tool_calls"])]
                verdict = " ".join(v for v in found if v) or None
            if verdict and len(trace["critic"]) < CRITIC_RETRIES:
                trace["critic"].append(verdict)
                await emit({"type": "critic", "reason": verdict})
                messages.append({"role": "user", "content": f"{CRITIC_NOTE} {verdict}"})
                continue
            trace["stop"] = "answer" if reply.stop_reason == "end_turn" else reply.stop_reason
            trace["answer"] = reply.text or None
            break
        # run every tool call; all results go back to the model in one message. A step may ask for many
        # calls at once: before each one, check that its result would still leave room for the answer
        results = []
        for c in reply.calls:
            step_results = pending_tokens(trace)
            done = [len(r["content"]) for r in results]
            guess = (max(done) // CHARS_PER_TOKEN) if done else 300  # this result's size, from the ones before
            if over_budget(trace, limits, step_results + guess, next_step=False):
                rec = {"name": c["name"], "args": c["input"], "status": "skipped", "attempts": 0, "ms": 0,
                       "error": "budget", "result": SKIPPED.format(name=c["name"])}
            elif c["name"] == WIDGET_TOOL:
                rec, widget = widget_call(c["input"], trace["tool_calls"])
                if widget is not None:
                    trace["widget"] = widget
                    await emit({"type": "widget", "step": len(trace["steps"]), "widget": widget})
            else:
                rec = await run_tool(c["name"], c["input"])
            trace["tool_calls"].append({**rec, "input": c["input"], "step": len(trace["steps"])})
            await emit({"type": "tool", "step": len(trace["steps"]), "name": c["name"], "status": rec["status"],
                        "ms": rec["ms"]})
            results.append({"type": "tool_result", "tool_use_id": c["id"], "content": rec["result"],
                            **({"is_error": True} if rec["status"] != "ok" else {})})
        messages.append({"role": "user", "content": results})

    if not refusal:  # the output rail: images, foreign links, leaked prompt, warning about a document
        trace["answer"] = guard.check_output(trace["answer"], question, trace, system)
    trace["guards"] = guard.decisions[first_decision:]
    trace["seconds"] = round(time.perf_counter() - started, 2)
    trace["timing"] = timing(trace)
    trace["messages"] = messages
    return trace


def timing(trace):
    """Where the time of one request went, in ms: model calls, tool calls, and inside search_docs the
    search stages (embed, vector, bm25, rerank) as the MCP server measured them. "other" is the rest of
    the wall time: the loop itself, the critic, streaming to the client."""
    model = sum(s.get("ms", 0) for s in trace["steps"])
    tools = sum(c.get("ms", 0) for c in trace["tool_calls"])
    search = Counter()
    for c in trace["tool_calls"]:
        search.update(c.get("stages_ms") or {})
    total = round(trace["seconds"] * 1000)
    return {"total": total, "model": model, "tools": tools, "other": max(total - model - tools, 0),
            "search": {k: round(v) for k, v in search.items()},
            "first_call_ttft": trace["steps"][0].get("ttft_ms") if trace["steps"] else None}
