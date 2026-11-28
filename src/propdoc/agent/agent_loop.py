"""The agent loop: ask the model, run the tools it asks for, give it the results, repeat until it answers.

One request goes like this:

    question -> model -> tool calls? --yes--> run each tool (tool_runner) -> results back to model -> ...
                                     --no---> the answer (stop = "answer")

Before every model call check_limits() looks at steps, tokens, dollars, time and repeated calls.
When a limit is hit, the loop makes one last model call with tools forbidden, so the user gets a
partial answer from what was found; the trace records which limit stopped it (stop = "max_usd: ...").

The trace (a dict) records everything: every model step with its tokens, every tool call with its
status and result, the answer, the stop reason, the cost and the time. Evals score it later.

Who uses it: agent/cli.py calls run_agent() once per question. It does not know which tools exist or
how they are guarded: it only gets a run_tool(name, args) function from tool_runner.make_runner().
"""

import json
import time
from collections import Counter

from .llm import usd

LIMITS = {"max_steps": 8,  # model calls before the final one
          "max_tokens": 60_000,  # input + output tokens of the whole request
          "max_usd": 0.05,  # cost of the whole request
          "max_seconds": 120,  # wall time of the whole request
          "max_repeats": 2}  # the same tool with the same arguments
FINAL = ("Stop here: {reason}. Do not call tools. Answer now from what the tool results above contain, "
         "say that the answer is partial and what is missing.")


def check_limits(trace, limits, seconds):
    """The reason to stop now (a text starting with the limit's name), or None to go on.

    Tokens and dollars are checked ahead: every call resends the whole history, so the next call costs
    at least as much as the last one, and the final call without tools costs about the same again.
    The loop stops while both still fit, so the request ends close to the budget, not over it."""
    if len(trace["steps"]) >= limits["max_steps"]:
        return f"max_steps: {len(trace['steps'])} model calls"
    last = trace["steps"][-1] if trace["steps"] else {"tokens_in": 0, "tokens_out": 0}
    last_tokens = last["tokens_in"] + last["tokens_out"]
    tokens = trace["tokens_in"] + trace["tokens_out"]
    if tokens + 2 * last_tokens > limits["max_tokens"]:
        return f"max_tokens: {tokens} tokens spent, the next two calls would pass {limits['max_tokens']}"
    last_usd = usd(trace.get("model", ""), last["tokens_in"], last["tokens_out"])
    if trace["usd"] + 2 * last_usd > limits["max_usd"]:
        return f"max_usd: ${trace['usd']:.4f} spent, the next two calls would pass ${limits['max_usd']}"
    if seconds >= limits["max_seconds"]:
        return f"max_seconds: {seconds:.0f} s"
    calls = Counter((c["name"], json.dumps(c["input"], sort_keys=True)) for c in trace["tool_calls"])
    repeated = [name for (name, _), n in calls.items() if n > limits["max_repeats"]]
    if repeated:
        return f"max_repeats: {repeated[0]} called with the same arguments {limits['max_repeats'] + 1} times"
    return None


def run_agent(llm, question, specs, run_tool, system, limits=LIMITS, history=None):
    """Answer one question and return its trace.

    llm: an object with chat() (llm.Claude, or a fake in tests); specs: from prompts.load_tool_specs();
    run_tool(name, args) -> a tool_runner record; system: the system prompt; limits: overrides of LIMITS;
    history: earlier messages of the conversation (for memory, step 3)."""
    limits = {**LIMITS, **(limits or {})}
    messages = list(history or []) + [{"role": "user", "content": question}]
    trace = {"question": question, "model": getattr(llm, "model", "?"), "answer": None, "stop": None,
             "partial": False, "steps": [], "tool_calls": [], "tokens_in": 0, "tokens_out": 0, "usd": 0.0}
    started = time.perf_counter()

    def call(final=False):
        """One model call: send the messages, count tokens and cost, record the step, keep the reply."""
        reply = llm.chat(system, messages, specs, final=final)
        trace["tokens_in"] += reply.tokens_in
        trace["tokens_out"] += reply.tokens_out
        trace["usd"] += usd(trace["model"], reply.tokens_in, reply.tokens_out)
        trace["steps"].append({"text": reply.text, "calls": [{"name": c["name"], "input": c["input"]}
                                                             for c in reply.calls],
                               "stop_reason": reply.stop_reason, "final": final,
                               "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out})
        messages.append({"role": "assistant", "content": reply.blocks})
        return reply

    while True:
        # a limit: one last call without tools, the answer is partial
        reason = check_limits(trace, limits, time.perf_counter() - started)
        if reason:
            trace["stop"], trace["partial"] = reason, True
            if messages[-1]["role"] == "user" and isinstance(messages[-1]["content"], list):
                messages[-1]["content"].append({"type": "text", "text": FINAL.format(reason=reason)})
            else:
                messages.append({"role": "user", "content": FINAL.format(reason=reason)})
            trace["answer"] = call(final=True).text or None
            break
        # no tool calls: this is the answer
        reply = call()
        if not reply.calls:
            trace["stop"] = "answer" if reply.stop_reason == "end_turn" else reply.stop_reason
            trace["answer"] = reply.text or None
            break
        # run every tool call; all results go back to the model in one message
        results = []
        for c in reply.calls:
            rec = run_tool(c["name"], c["input"])
            trace["tool_calls"].append({**rec, "input": c["input"], "step": len(trace["steps"])})
            results.append({"type": "tool_result", "tool_use_id": c["id"], "content": rec["result"],
                            **({"is_error": True} if rec["status"] != "ok" else {})})
        messages.append({"role": "user", "content": results})

    trace["seconds"] = round(time.perf_counter() - started, 2)
    trace["messages"] = messages
    return trace
