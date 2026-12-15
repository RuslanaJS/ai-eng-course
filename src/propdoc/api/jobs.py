"""Background jobs: a buyer's checklist of up to 10 questions, answered by a worker process while the client
asks for the state now and then.

    POST /jobs/checklist   -> 202 {job_id, status_url}: the job is written to Redis and put in the arq queue
    GET  /jobs/{job_id}    -> JobOut: queued / running / done, how many questions are answered, the answers
    worker (make worker)   -> buyer_checklist(job_id) in api/worker.py calls run_checklist() below

Why a queue with a worker and not FastAPI's BackgroundTasks: a BackgroundTasks job lives in the memory of the
API process, so a restart or a deploy loses it and it stays "running" for ever. Here the job waits in Redis:
the API can restart at any time, and if the worker stops in the middle, arq runs the job again when a worker
is back ("Jobs may be called more than once!" in the arq documentation). That is why run_checklist() is safe
to repeat: every answered question is written to Redis at once (item:<n>), and a repeated run skips them; a
question the worker was working on when it stopped is asked again (it has no side effect: the API agent is
read-only), and an identical answered question comes from the answer cache.

Every question goes the same way as POST /agent: the cache first, then a reservation from the client's daily
budget, the agent within it, the real cost settled, a good answer stored in the cache. When the budget runs
out in the middle, the rest of the questions get the status "budget" instead of an answer.

The job state is one Redis hash job:<id> (status, client, questions, item:<n> answers, times), kept for
7 days. Only the client that created a job can read it; another key gets 404, as if it did not exist.

Who uses it: api/app.py (create_job, read_job), api/worker.py (run_checklist, mark).
"""

import asyncio
import json
import logging
import time
import uuid

import anthropic

from ..agent.fallback import model_error
from ..observability.observer import Observer
from .agent_service import to_answer
from .cache import cache_key, should_cache
from .limits import LimitExceeded
from .schemas import AgentOut, JobItem, JobOut

log = logging.getLogger("propdoc.api.jobs")
JOB_TTL = 7 * 24 * 3600  # seconds a job and its answers stay readable


def job_key(job_id):
    """The Redis hash of one job."""
    return f"job:{job_id}"


def now_iso():
    """The current UTC time as text, for created_at and finished_at."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


async def create_job(redis, job_id, client, questions):
    """Write a new job in the state "queued" (before it is put in the queue, so a fast worker finds it)."""
    key = job_key(job_id)
    await redis.hset(key, mapping={"status": "queued", "client": client, "total": len(questions),
                                   "questions": json.dumps(questions, ensure_ascii=False),
                                   "created_at": now_iso()})
    await redis.expire(key, JOB_TTL)


async def mark(redis, job_id, status):
    """Set the status of a job; "done" and "failed" also record the time."""
    fields = {"status": status}
    if status in ("done", "failed"):
        fields["finished_at"] = now_iso()
    await redis.hset(job_key(job_id), mapping=fields)


async def read_job(redis, job_id, client):
    """The job as JobOut, or None if there is no such job or it belongs to another client."""
    state = await redis.hgetall(job_key(job_id))
    if not state or state.get("client") != client:
        return None
    questions = json.loads(state["questions"])
    items = [JobItem(**json.loads(state[f"item:{i}"])) for i in range(len(questions)) if f"item:{i}" in state]
    usd = sum(item.answer.usd for item in items if item.answer)
    return JobOut(job_id=job_id, status=state["status"], total=int(state["total"]), processed=len(items),
                  usd=round(usd, 6), items=items, created_at=state["created_at"],
                  finished_at=state.get("finished_at"))


async def answer_one(question, client, service, cache, limits, observer=None):
    """One question of a checklist, as POST /agent answers it; returns a JobItem. Every question is a request
    of its own for the observer (the observer.Observer of the worker; None: not observed)."""
    trace_id = uuid.uuid4().hex
    async with (observer or Observer()).request(trace_id, question, client, "/jobs/checklist",
                                                metadata=service.fingerprint()) as watch:
        return await answer_watched(question, client, service, cache, limits, watch)


async def answer_watched(question, client, service, cache, limits, watch):
    """The work of answer_one() inside its Watch: the cache, the budget, the agent, the cache again."""
    started = time.perf_counter()
    key = cache_key(question, service.fingerprint())
    stored = await cache.get(key)
    if stored:
        watch.cached(stored["answer"])
        answer = AgentOut(**{**stored, "usd": 0.0, "cached": True, "trace_id": watch.trace_id,
                             "seconds": round(time.perf_counter() - started, 3)})
        return JobItem(question=question, status="done", answer=answer)
    try:
        reservation = await limits.reserve(client, service.limits["max_usd"])
    except LimitExceeded as e:
        watch.failed(e)
        return JobItem(question=question, status="budget", detail=str(e))
    try:
        trace = await service.answer(question, max_usd=reservation.amount, watch=watch)
    except anthropic.APIError as e:
        watch.failed(e)
        await limits.settle(reservation, watch.usd)  # the model calls before the failed one were paid for
        return JobItem(question=question, status="error", detail=model_error(e))
    except BaseException:
        # the worker is stopping (the job is cancelled) or the run broke: the model calls that had finished are
        # charged, the rest of the reservation is given back; the question is asked again later
        await asyncio.shield(limits.settle(reservation, watch.usd))
        raise
    watch.done(trace)
    await limits.settle(reservation, trace["usd"])
    answer = to_answer(trace, watch.trace_id)
    if should_cache(trace):
        await cache.put(key, answer.model_dump(exclude={"trace_id", "cached"}))
    return JobItem(question=question, status="done", answer=answer)


async def run_checklist(job_id, redis, service, cache, limits, observer=None):
    """Answer every question of the job that has no answer yet, writing each one to Redis as soon as it is
    ready, then mark the job done. Safe to run again after a stop: answered questions are skipped."""
    key = job_key(job_id)
    state = await redis.hgetall(key)
    if not state:
        log.warning("job %s: not found (expired?)", job_id)
        return
    await mark(redis, job_id, "running")
    for i, question in enumerate(json.loads(state["questions"])):
        if await redis.hexists(key, f"item:{i}"):
            continue  # answered in an earlier run of this job
        item = await answer_one(question, state["client"], service, cache, limits, observer)
        await redis.hset(key, f"item:{i}", item.model_dump_json())
        log.info("job %s: question %d %s", job_id, i + 1, item.status)
    await mark(redis, job_id, "done")
