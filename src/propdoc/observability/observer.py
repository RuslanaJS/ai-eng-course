"""What the API and the worker use to watch requests: one Observer per process, one `async with` per request.

    observer = Observer.from_env(redis)                     # at start-up (api/app.py, api/worker.py)
    async with observer.request(trace_id, question, client, "/agent", guard) as watch:
        trace = await service.answer(question, watch=watch)
        watch.done(trace)                                   # or watch.cached(answer), watch.failed(error)
    await observer.close()                                  # on shutdown: pending alerts and traces go out

When the block ends, whatever happened in it, the request gets
    1. its trace in Langfuse (trace.py), if the keys are set
    2. one JSON line in the log: the same trace id, outcome, cost, time and stages (so the stages can be read
       without Langfuse too)
    3. one record in the metrics (metrics.py)
    4. a check of the spend alert (alerts.py), in a task of its own: the client does not wait for Telegram

The terminal commands (make ask-agent, make chat) have no Redis: Observer.from_env() gives them the traces only.
Observer() without arguments observes nothing; the evals and the tests of the agent run with it.

Who uses it: api/app.py, api/deps.py (refused()), api/jobs.py, api/worker.py, agent/cli.py, agent/chat.py.
"""

import asyncio
import contextlib
import json
import logging
import time

from .alerts import SpendAlert
from .metrics import Metrics, says_no_data
from .trace import RequestTrace, make_client

log = logging.getLogger("propdoc.requests")
CLOSE_TIMEOUT = 15  # seconds to wait for pending alerts on shutdown


def setup_logging():
    """Show the propdoc loggers at INFO on stderr: uvicorn and arq configure only their own loggers, so without
    this the request lines go nowhere. httpx logs every URL at INFO, and the Telegram URL holds the bot token."""
    logger = logging.getLogger("propdoc")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logging.getLogger("httpx").setLevel(logging.WARNING)


class Watch(RequestTrace):
    """One request being observed: the wrappers of RequestTrace and how the request ended."""

    def __init__(self, client=None, trace_id=None, question="", user="", endpoint="", guard=None, metadata=None):
        """The arguments of RequestTrace."""
        super().__init__(client, trace_id, question, user, endpoint, guard, metadata)
        self.trace_id, self.user, self.endpoint = trace_id, user, endpoint
        self.trace, self.error, self.cached_answer = None, None, None

    def done(self, trace):
        """The agent answered: keep its trace."""
        self.trace = trace

    def cached(self, answer):
        """The answer came from the cache."""
        self.cached_answer = answer or ""

    def failed(self, error):
        """The request failed with this exception (the endpoint turned it into an answer for the client)."""
        self.error = error

    def outcome(self):
        """How the request ended, as one word (metrics.py lists them)."""
        if self.trace is not None:
            if self.trace["stop"].startswith("blocked"):
                return "blocked"
            return "partial" if self.trace["partial"] else "ok"
        if self.cached_answer is not None:
            return "cached"
        if isinstance(self.error, (asyncio.CancelledError, GeneratorExit)):
            return "cancelled"
        if type(self.error).__name__ == "LimitExceeded":  # a job's question after the daily budget ran out
            return "no_budget"
        return "model_error" if type(self.error).__module__.startswith("anthropic") else "error"

    def record(self):
        """The numbers of this request for the metrics: no question, no answer."""
        trace = self.trace or {"tool_calls": [], "critic": [], "answer": None, "fallback": None}
        return {"id": self.trace_id, "client": self.user, "endpoint": self.endpoint, "outcome": self.outcome(),
                "seconds": round(time.perf_counter() - self.started, 3), "ttft": self.ttft, "usd": round(self.usd, 6),
                "tokens": self.tokens_in + self.tokens_out, "status": getattr(self.error, "status_code", None),
                "critic": len(trace["critic"]), "no_data": self.trace is not None and says_no_data(trace),
                "fallback": bool(trace["fallback"]),
                "degraded": sum(bool(c.get("degraded")) for c in trace["tool_calls"]),
                "tool_failures": sum(c["status"] in ("unavailable", "schema_error") for c in trace["tool_calls"])}

    def line(self):
        """The JSON log line: the record and the stages of the agent's trace."""
        trace = self.trace or {"steps": [], "tool_calls": [], "guards": [], "stop": None}
        steps = [{k: s[k] for k in ("ms", "ttft_ms", "tokens_in", "tokens_out", "cache_read", "cache_write")}
                 for s in trace["steps"]]
        tools = [{"name": c["name"], "status": c["status"], "ms": c["ms"], **(
            {"stages_ms": c["stages_ms"]} if c.get("stages_ms") else {})} for c in trace["tool_calls"]]
        return {**self.record(), "stop": trace["stop"], "model_calls": steps, "tools": tools, "guards": trace["guards"]}


class Observer:
    """The Langfuse client, the metrics and the spend alert of one process; any of them may be missing."""

    def __init__(self, client=None, metrics=None, alert=None):
        """client: from trace.make_client(); metrics: metrics.Metrics; alert: alerts.SpendAlert."""
        self.client, self.metrics, self.alert = client, metrics, alert
        self.pending = set()  # alert checks still running

    @classmethod
    def from_env(cls, redis=None, network=True):
        """Langfuse from its keys; metrics and the alert when there is a Redis. network=False (tests): nothing is
        sent to Langfuse or Telegram, even when a developer's .env has their keys."""
        metrics = Metrics(redis) if redis is not None else None
        alert = SpendAlert.from_env(metrics) if metrics else None
        if alert and not network:
            alert.sender = None
        return cls(make_client() if network else None, metrics, alert)

    @contextlib.asynccontextmanager
    async def request(self, trace_id, question, user, endpoint, guard=None, metadata=None):
        """Observe one request: yields its Watch and records it when the block ends, also after an error or
        when the client has left (the cancellation goes on afterwards)."""
        watch = Watch(self.client, trace_id, question, user, endpoint, guard, metadata)
        try:
            yield watch
        except BaseException as e:
            if watch.error is None:
                watch.error = e
            raise
        finally:
            await asyncio.shield(self.finish(watch))

    async def finish(self, watch):
        """End the trace, write the log line, record the metrics and start the alert check."""
        watch.finish(watch.trace, watch.error if watch.trace is None and watch.cached_answer is None else None,
                     watch.cached_answer)
        if self.metrics is None:
            return
        log.info("%s", json.dumps(watch.line(), ensure_ascii=False))
        await self.metrics.record(watch.record())
        if self.alert is not None and watch.usd > 0:
            task = asyncio.create_task(self.alert.check())
            self.pending.add(task)  # asyncio keeps only weak references to tasks
            task.add_done_callback(self.pending.discard)

    async def refused(self, user):
        """Count a request answered with 429."""
        if self.metrics is not None:
            await self.metrics.refused(user)

    async def close(self):
        """Wait for the alerts being sent, then send the traces still in memory."""
        if self.pending:
            await asyncio.wait(self.pending, timeout=CLOSE_TIMEOUT)
        if self.client is not None:
            await asyncio.to_thread(self.client.shutdown)
