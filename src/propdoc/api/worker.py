"""The background worker: a separate process that takes jobs from the arq queue in Redis and runs them.

    make worker                    # uv run arq propdoc.api.worker.WorkerSettings
    docker compose: the service "worker"

What it holds for its whole life (startup() builds it, shutdown() closes it): its own Redis client for the
job state, the limits, the cache and the metrics (the same keys as the API), its own Observer (traces, spend
alert) and its own AgentService (a model client and an MCP connection). It shares
nothing in memory with the API: everything goes through Redis.

arq calls startup() and shutdown() in two different asyncio tasks, but the MCP client must be closed in the
task that opened it (anyio refuses otherwise). So everything is opened and closed by one task of its own,
keep_open(), which waits between the two for the signal to close.

A job that raises is retried by arq up to MAX_TRIES times (after a stop of the worker too); after the last
try it is marked "failed". A run can take long (10 questions x up to 2 minutes), so the job timeout is 30
minutes, not arq's default of 5.

Who uses it: `make worker` and the worker service of docker compose; the API puts jobs in its queue
(api/app.py); the work itself is api/jobs.py.
"""

import asyncio
import contextlib
import logging
import os

import redis.asyncio as aioredis
from arq.connections import RedisSettings
from dotenv import load_dotenv

from ..observability.observer import Observer, setup_logging
from .agent_service import AgentService
from .cache import TTL as CACHE_TTL
from .cache import AnswerCache
from .jobs import mark, run_checklist
from .limits import Limits

load_dotenv()  # before WorkerSettings reads REDIS_URL
REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
MAX_TRIES = 3
log = logging.getLogger("propdoc.api.worker")


async def keep_open(ctx, ready, stop):
    """Open what the jobs need, put it into ctx, signal `ready`, wait for `stop`, then close it all."""
    setup_logging()
    async with contextlib.AsyncExitStack() as stack:
        redis = aioredis.from_url(REDIS_URL, decode_responses=True)
        stack.push_async_callback(redis.aclose)
        ctx["state"] = redis
        ctx["limits"] = Limits.from_env(redis)
        ctx["cache"] = AnswerCache(redis, int(os.getenv("PROPDOC_CACHE_TTL", str(CACHE_TTL))))
        ctx["observer"] = Observer.from_env(redis)
        stack.push_async_callback(ctx["observer"].close)
        ctx["service"] = await AgentService.start(stack)
        ready.set()
        await stop.wait()


async def startup(ctx):
    """Start keep_open() in its own task and wait until everything is open (or it failed)."""
    ready, stop = asyncio.Event(), asyncio.Event()
    task = asyncio.create_task(keep_open(ctx, ready, stop))
    ctx["resources"] = (task, stop)
    waiter = asyncio.create_task(ready.wait())
    await asyncio.wait({task, waiter}, return_when=asyncio.FIRST_COMPLETED)
    if task.done():  # opening failed: report its error instead of starting a worker without an agent
        waiter.cancel()
        task.result()


async def shutdown(ctx):
    """Tell keep_open() to close the model client, the MCP connection and Redis, and wait for it."""
    task, stop = ctx["resources"]
    stop.set()
    await task


async def buyer_checklist(ctx, job_id):
    """The arq job: answer the questions of job `job_id` (api/jobs.py). On an error arq tries again; after
    the last try the job is marked failed, so the client does not wait for ever."""
    try:
        await run_checklist(job_id, ctx["state"], ctx["service"], ctx["cache"], ctx["limits"], ctx["observer"])
    except Exception:
        if ctx.get("job_try", 1) >= MAX_TRIES:
            await mark(ctx["state"], job_id, "failed")
        log.exception("job %s: try %s failed", job_id, ctx.get("job_try"))
        raise


class WorkerSettings:
    """What `arq propdoc.api.worker.WorkerSettings` reads: the job functions and how to run them."""

    functions = (buyer_checklist,)
    on_startup = startup
    on_shutdown = shutdown
    redis_settings = RedisSettings.from_dsn(REDIS_URL)
    job_timeout = 1800
    max_tries = MAX_TRIES
