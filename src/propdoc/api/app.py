"""The PropDoc API: the agent of HW3 over HTTP, as JSON or as a stream of events.

    make api                                   # http://127.0.0.1:8000, documentation on /docs
    curl -s localhost:8000/agent -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
         -d '{"question": "Czy obywatel Ukrainy potrzebuje zezwolenia na zakup mieszkania?"}'
    curl -N localhost:8000/agent/stream -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d '{...}'

Endpoints:
    GET  /               the HTML page: a question, the streamed answer, the widget, approve/reject (static/index.html)
    GET  /me             which client this key belongs to (the page checks a key with it; no model call)
    GET  /health         is the process up, which model, is the agent ready, does Redis answer (no key)
    GET  /metrics        latency, traffic, errors, saturation and cost of the last N minutes, per key; only for the
                         keys in PROPDOC_ADMINS (observability/metrics.py)
    POST /agent          one question -> schemas.AgentOut (JSON)
    POST /agent/stream   the same question as Server-Sent Events: step, token, restart (drop the text of
                         this step, another model starts again), tool, critic, limit, then done (the AgentOut)
                         or error
    POST /jobs/checklist up to 10 questions answered in the background -> 202 {job_id, status_url}
    GET  /jobs/{job_id}  the state of such a job and the answers so far (api/jobs.py, api/worker.py)
    POST /actions/{id}/approve   run a side effect the agent proposed (save_report), once (api/actions.py)
    POST /actions/{id}/reject    drop it

How a request goes, in this order:
    1. deps.require_key checks the key            401
    2. deps.admit counts the request and reserves its budget (api/limits.py)
                                                  429 + Retry-After over a limit, 503 without Redis
    3. FastAPI validates the body                 422 if it does not fit schemas.AgentIn; the endpoint does not
                                                  run, so bad_body() gives the reservation back
    3a. personal data in the question is replaced with placeholders (agent/guards.py); the cache key, the
        trace and the logs see only the placeholders, the answer to the client has the values back
    4. the cache (api/cache.py)                   a stored answer: returned at once, the reservation back
    5. the agent (AgentService), within the reserved budget
                                                  the backup model if the main one does not answer
                                                  (agent/fallback.py); 503 + Retry-After if neither does, 502 if
                                                  the API rejects the request
    6. the real cost replaces the reservation; a good answer is stored in the cache
In a stream the status 200 is already sent when the agent fails, so the failure is an `error` event.

What lives for the whole process (created once in lifespan(), closed on shutdown): the API keys, the Redis
client, the arq queue, the AsyncAnthropic client and the MCP connection (the last two inside AgentService). Nothing
blocking runs inside the endpoints: the model, Redis and the MCP server are awaited, ordinary tools run in
worker threads.

Who uses it: `make api` (uvicorn propdoc.api.app:app); tests build their own app with
create_app(start=False, redis=fakeredis, queue=a fake queue).
"""

import asyncio
import contextlib
import logging
import os
import time
import uuid
from collections.abc import AsyncIterable
from pathlib import Path
from typing import Annotated

import anthropic
import redis.asyncio as aioredis
from arq import create_pool
from arq.connections import RedisSettings
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.exception_handlers import request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse
from fastapi.sse import EventSourceResponse, ServerSentEvent
from redis.exceptions import RedisError

from ..agent.agent_loop import LIMITS
from ..agent.fallback import PAUSE, is_temporary, model_error
from ..agent.guards import Guard
from ..agent.llm import MODEL
from ..observability.observer import Observer, setup_logging
from .actions import ActionError, Actions, propose_for
from .agent_service import AgentService, to_answer
from .cache import TTL as CACHE_TTL
from .cache import AnswerCache, cache_key, should_cache
from .deps import admit, get_cache, get_queue, get_service, require_admin, require_key
from .jobs import create_job, read_job
from .keys import load_keys
from .limits import Limits
from .schemas import ActionOut, AgentIn, AgentOut, ChecklistIn, ErrorOut, JobAccepted, JobOut

log = logging.getLogger("propdoc.api")
REDIS_URL = "redis://localhost:6379/0"  # docker compose sets REDIS_URL to the redis service
PAGE = Path(__file__).parent / "static" / "index.html"
ERRORS = {code: {"model": ErrorOut} for code in (401, 429, 502, 503)}
Admitted = Annotated[tuple, Depends(admit)]  # (client name, budget reservation); 401/429/503 before the endpoint
Service = Annotated[AgentService, Depends(get_service)]
Cache = Annotated[AnswerCache, Depends(get_cache)]
Client = Annotated[str, Depends(require_key)]
Queue = Annotated[object, Depends(get_queue)]


def model_failure(e):
    """The answer for a client whose question no model could answer: 503 with Retry-After while both models are
    temporarily down, 502 for an error that waiting does not repair (a bad key, a rejected request)."""
    if is_temporary(e):
        return HTTPException(503, model_error(e), headers={"Retry-After": str(PAUSE)})
    return HTTPException(502, model_error(e))


def for_client(answer, guard):
    """The answer as the client sees it: the placeholders of the client's personal data replaced by the values
    (the cache keeps the placeholders)."""
    return answer.model_copy(update={"answer": guard.unmask(answer.answer)})


def from_cache(stored, trace_id, started):
    """A cached answer as the answer of this request: no cost, its own trace id and time."""
    return AgentOut(**{**stored, "usd": 0.0, "cached": True, "trace_id": trace_id,
                       "seconds": round(time.perf_counter() - started, 3)})


def create_app(start=True, redis=None, queue=None, observer=None):
    """Build the FastAPI application.
    start=False skips the agent and the MCP connection in the lifespan: tests put a fake service in with
    dependency_overrides. redis: a ready client (fakeredis in tests); by default one is created from
    REDIS_URL at start-up. queue: an object with enqueue_job() (a fake in tests); by default the arq queue
    on the same Redis. observer: an observability.observer.Observer (tests); by default the one of
    the environment; with start=False it sends nothing to Langfuse or Telegram."""

    @contextlib.asynccontextmanager
    async def lifespan(app):
        """Runs once before the first request and once after the last one: load the keys, connect to Redis,
        build the agent, and close everything on shutdown."""
        load_dotenv()
        setup_logging()
        app.state.keys = load_keys()
        async with contextlib.AsyncExitStack() as stack:
            client, jobs = redis, queue
            url = os.getenv("REDIS_URL", REDIS_URL)
            if client is None:
                client = aioredis.from_url(url, decode_responses=True)
                stack.push_async_callback(client.aclose)
            if jobs is None and redis is None:
                jobs = await create_pool(RedisSettings.from_dsn(url))
                stack.push_async_callback(jobs.aclose)
            app.state.redis, app.state.queue = client, jobs
            app.state.limits = Limits.from_env(client)
            app.state.cache = AnswerCache(client, int(os.getenv("PROPDOC_CACHE_TTL", str(CACHE_TTL))))
            app.state.actions = Actions(client)
            app.state.observer = observer or Observer.from_env(client, network=start)
            stack.push_async_callback(app.state.observer.close)
            app.state.max_usd = LIMITS["max_usd"]  # what one request may reserve from a daily budget
            app.state.service = await AgentService.start(stack) if start else None
            yield

    app = FastAPI(title="PropDoc API", lifespan=lifespan,
                  description="Questions about buying a home in Poland, answered by the PropDoc agent from laws "
                              "and NBP reports, with citations. Not legal advice.")

    async def settle(reservation, cost):
        """Replace a budget reservation with the real cost of the request."""
        await app.state.limits.settle(reservation, cost)

    @app.exception_handler(RequestValidationError)
    async def bad_body(request, error):
        """FastAPI's own 422, after the budget that deps.admit() reserved for this request is given back."""
        reservation = getattr(request.state, "reservation", None)
        if reservation is not None:
            await settle(reservation, 0.0)
        return await request_validation_exception_handler(request, error)

    @app.get("/", include_in_schema=False)
    async def page():
        """The one HTML page of PropDoc. It needs no key itself: the key is typed into the page and sent with
        each request to /agent/stream and /actions."""
        return FileResponse(PAGE, media_type="text/html")

    @app.get("/health")
    async def health(service: Service):
        """Is the API up: the model, whether the agent (with its MCP connection) is ready, whether Redis answers."""
        try:
            redis_ok = bool(await app.state.redis.ping())
        except RedisError:
            redis_ok = False
        return {"ok": service is not None and redis_ok,
                "model": getattr(getattr(service, "llm", None), "model", MODEL),
                "agent": service is not None, "redis": redis_ok}

    @app.get("/me", responses={401: {"model": ErrorOut}})
    async def me(client: Client):
        """The client name of this key, or 401. Costs nothing: no model, no budget, not counted in the rate limit."""
        return {"client": client}

    @app.get("/metrics", responses={code: {"model": ErrorOut} for code in (401, 403, 503)})
    async def metrics(admin: Annotated[str, Depends(require_admin)],
                      minutes: Annotated[int, Query(ge=1, le=1440)] = 60):
        """The four signals (latency, traffic, errors, saturation) and the cost of the last `minutes`, with what
        every key spent: where the spend alert sends you."""
        try:
            return await app.state.observer.metrics.report(minutes, app.state.limits)
        except RedisError:
            raise HTTPException(503, "the metrics are unavailable, try again later",
                                headers={"Retry-After": "30"}) from None

    @app.post("/agent", response_model=AgentOut, responses=ERRORS)
    async def agent(body: AgentIn, admitted: Admitted, service: Service, cache: Cache):
        """Answer one question with the agent and return the answer, its sources, the tools it used and the cost."""
        client, reservation = admitted
        trace_id, started = uuid.uuid4().hex, time.perf_counter()
        guard = Guard()
        question = guard.mask(body.question)
        async with app.state.observer.request(trace_id, question, client, "/agent", guard,
                                              service.fingerprint()) as watch:
            key = cache_key(question, service.fingerprint())
            stored = await cache.get(key)
            if stored:
                watch.cached(stored["answer"])
                await settle(reservation, 0.0)
                log.info("trace %s client %s: cache hit", trace_id, client)
                return for_client(from_cache(stored, trace_id, started), guard)
            pending = []  # a save_report the agent proposes lands here, for the client to approve later
            try:
                trace = await service.answer(question, max_usd=reservation.amount, guard=guard, watch=watch,
                                             propose=propose_for(app.state.actions, client, pending))
            except anthropic.APIError as e:
                watch.failed(e)
                await settle(reservation, watch.usd)  # the model calls before the failed one were paid for
                log.warning("trace %s client %s: %s", trace_id, client, model_error(e))
                raise model_failure(e) from None
            watch.done(trace)
            await settle(reservation, trace["usd"])
            trace["pending_actions"] = pending
            answer = to_answer(trace, trace_id)
            if should_cache(trace):  # never an answer with a pending action: its save_report call was not "ok"
                await cache.put(key, answer.model_dump(exclude={"trace_id", "cached"}))
            log.info("trace %s client %s: %s, $%.4f, %.1f s", trace_id, client, trace["stop"].split(":")[0],
                     trace["usd"], time.perf_counter() - started)
            return for_client(answer, guard)

    @app.post("/agent/stream", response_class=EventSourceResponse, responses=ERRORS)
    async def agent_stream(body: AgentIn, admitted: Admitted, service: Service,
                           cache: Cache) -> AsyncIterable[ServerSentEvent]:
        """The same answer as /agent, as Server-Sent Events while the agent works. The agent runs in its own
        task and puts its events into a queue; this generator sends them on. If the client goes away, the
        generator is cancelled and cancels the agent, which closes the stream from the model API.
        A cached answer comes as one token event and done."""
        client, reservation = admitted
        trace_id, started = uuid.uuid4().hex, time.perf_counter()
        yield ServerSentEvent(event="start", data={"trace_id": trace_id})
        guard = Guard()
        question = guard.mask(body.question)
        async with app.state.observer.request(trace_id, question, client, "/agent/stream", guard,
                                              service.fingerprint()) as watch:
            key = cache_key(question, service.fingerprint())
            stored = await cache.get(key)
            if stored:
                watch.cached(stored["answer"])
                await settle(reservation, 0.0)
                log.info("trace %s client %s: cache hit (stream)", trace_id, client)
                answer = for_client(from_cache(stored, trace_id, started), guard)
                yield ServerSentEvent(event="token", data={"step": 0, "text": answer.answer})
                yield ServerSentEvent(event="done", data=answer.model_dump())
                return
            queue = asyncio.Queue()

            async def on_event(event):
                """Hand one event of the agent to the generator below."""
                await queue.put(event)

            pending = []
            task = asyncio.create_task(service.answer(question, on_event=on_event, max_usd=reservation.amount,
                                                      guard=guard, watch=watch,
                                                      propose=propose_for(app.state.actions, client, pending)))
            unmask = guard.stream()  # streamed text: placeholders back to the client's values
            task.add_done_callback(lambda _: queue.put_nowait(None))  # the end of the events
            settled = False
            try:
                while (event := await queue.get()) is not None:
                    kind = event.pop("type")
                    if kind == "restart":
                        unmask = guard.stream()  # the half of a placeholder it may hold is gone with the text
                    if kind == "token":
                        event["text"] = unmask(event["text"])
                    yield ServerSentEvent(event=kind, data=event)
                try:
                    trace = task.result()
                except anthropic.APIError as e:
                    watch.failed(e)
                    log.warning("trace %s client %s: %s", trace_id, client, model_error(e))
                    yield ServerSentEvent(event="error", data={"detail": model_error(e), "trace_id": trace_id,
                                                              "retry_after": PAUSE if is_temporary(e) else None})
                    return
                watch.done(trace)
                await settle(reservation, trace["usd"])
                settled = True
                trace["pending_actions"] = pending
                answer = to_answer(trace, trace_id)
                if should_cache(trace):
                    await cache.put(key, answer.model_dump(exclude={"trace_id", "cached"}))
                log.info("trace %s client %s: %s, $%.4f (stream)", trace_id, client, trace["stop"].split(":")[0],
                         trace["usd"])
                yield ServerSentEvent(event="done", data=for_client(answer, guard).model_dump())
            finally:
                task.cancel()
                if not settled:  # an error or a client that left: charge the model calls that had finished (the
                    # cost of one cut in the middle is unknown), so that leaving early does not avoid the budget
                    await asyncio.shield(settle(reservation, watch.usd))

    @app.post("/jobs/checklist", status_code=202, response_model=JobAccepted, responses=ERRORS)
    async def checklist(body: ChecklistIn, admitted: Admitted, queue: Queue):
        """Answer up to 10 questions in the background. Returns at once with the job id; the answers appear
        at GET /jobs/{job_id} as the worker writes them. The request counts once against the per-minute limit;
        each question is charged to the daily budget when the worker answers it."""
        client, reservation = admitted
        await settle(reservation, 0.0)  # admitted only to check there is budget left; questions pay their own
        job_id = uuid.uuid4().hex
        guard = Guard()  # the queue and the worker see only placeholders; they are not put back in job answers
        try:
            await create_job(app.state.redis, job_id, client, [guard.mask(q) for q in body.questions])
            await queue.enqueue_job("buyer_checklist", job_id, _job_id=job_id)
        except RedisError:
            raise HTTPException(503, "the job queue is unavailable, try again later",
                                headers={"Retry-After": "30"}) from None
        log.info("job %s client %s: %d questions queued", job_id, client, len(body.questions))
        return JobAccepted(job_id=job_id, status_url=f"/jobs/{job_id}")

    @app.get("/jobs/{job_id}", response_model=JobOut, responses={**ERRORS, 404: {"model": ErrorOut}})
    async def job(job_id: str, client: Client):
        """The state of a background job and the answers written so far. 404 for an unknown job and for a job
        of another client."""
        found = await read_job(app.state.redis, job_id, client)
        if found is None:
            raise HTTPException(404, "no such job")
        return found

    action_errors = {401: {"model": ErrorOut}, 404: {"model": ErrorOut}, 409: {"model": ErrorOut}}

    @app.post("/actions/{action_id}/approve", response_model=ActionOut, responses=action_errors)
    async def approve(action_id: str, client: Client):
        """Run a side effect the agent proposed in an earlier answer of this key (its pending_action), once.
        No body: what runs is exactly what was proposed. 404 for an unknown, expired or another client's action;
        409 for a rejected one or one that is running now."""
        try:
            done = await app.state.actions.approve(action_id, client)
        except ActionError as e:
            raise HTTPException(e.status, e.detail) from None
        log.info("action %s client %s: %s approved", action_id, client, done["tool"])
        return done

    @app.post("/actions/{action_id}/reject", response_model=ActionOut, responses=action_errors)
    async def reject(action_id: str, client: Client):
        """Drop a proposed side effect. 409 if it was already approved."""
        try:
            return await app.state.actions.reject(action_id, client)
        except ActionError as e:
            raise HTTPException(e.status, e.detail) from None

    return app


app = create_app()
