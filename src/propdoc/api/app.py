"""The PropDoc API: the agent of HW3 over HTTP, as JSON or as a stream of events.

    make api                                   # http://127.0.0.1:8000, documentation on /docs
    curl -s localhost:8000/agent -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
         -d '{"question": "Czy obywatel Ukrainy potrzebuje zezwolenia na zakup mieszkania?"}'
    curl -N localhost:8000/agent/stream -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d '{...}'

Endpoints:
    GET  /health         is the process up, which model, is the agent ready, does Redis answer (no key)
    POST /agent          one question -> schemas.AgentOut (JSON)
    POST /agent/stream   the same question as Server-Sent Events: step, token, tool, critic, limit, then
                         done (the AgentOut) or error

How a request goes, in this order:
    1. FastAPI validates the body                 422 if it does not fit schemas.AgentIn
    2. deps.require_key checks the key            401
    3. deps.admit counts the request and reserves its budget (api/limits.py)
                                                  429 + Retry-After over a limit, 503 without Redis
    4. the cache (api/cache.py)                   a stored answer: returned at once, the reservation back
    5. the agent (AgentService), within the reserved budget
                                                  502 with a reason if the model API fails
    6. the real cost replaces the reservation; a good answer is stored in the cache
In a stream the status 200 is already sent when the agent fails, so the failure is an `error` event.

What lives for the whole process (created once in lifespan(), closed on shutdown): the API keys, the Redis
client, the AsyncAnthropic client and the MCP connection (the last two inside AgentService). Nothing
blocking runs inside the endpoints: the model, Redis and the MCP server are awaited, ordinary tools run in
worker threads.

Who uses it: `make api` (uvicorn propdoc.api.app:app); tests build their own app with
create_app(start=False, redis=fakeredis).
"""

import asyncio
import contextlib
import logging
import os
import time
import uuid
from collections.abc import AsyncIterable
from typing import Annotated

import anthropic
import redis.asyncio as aioredis
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent
from redis.exceptions import RedisError

from ..agent.agent_loop import LIMITS
from ..agent.llm import MODEL
from .agent_service import AgentService, to_answer
from .cache import TTL as CACHE_TTL
from .cache import AnswerCache, cache_key, should_cache
from .deps import admit, get_cache, get_service
from .keys import load_keys
from .limits import Limits
from .schemas import AgentIn, AgentOut, ErrorOut

log = logging.getLogger("propdoc.api")
REDIS_URL = "redis://localhost:6379/0"  # docker compose sets REDIS_URL to the redis service
ERRORS = {code: {"model": ErrorOut} for code in (401, 429, 502, 503)}
Admitted = Annotated[tuple, Depends(admit)]  # (client name, budget reservation); 401/429/503 before the endpoint
Service = Annotated[AgentService, Depends(get_service)]
Cache = Annotated[AnswerCache, Depends(get_cache)]


def model_error(e):
    """A short reason for a failed model call, without the request details."""
    status = getattr(e, "status_code", None)
    return f"the model API failed ({type(e).__name__}{f' {status}' if status else ''}); try again later"


def from_cache(stored, trace_id, started):
    """A cached answer as the answer of this request: no cost, its own trace id and time."""
    return AgentOut(**{**stored, "usd": 0.0, "cached": True, "trace_id": trace_id,
                       "seconds": round(time.perf_counter() - started, 3)})


def create_app(start=True, redis=None):
    """Build the FastAPI application.
    start=False skips the agent and the MCP connection in the lifespan: tests put a fake service in with
    dependency_overrides. redis: a ready client (fakeredis in tests); by default one is created from
    REDIS_URL at start-up."""

    @contextlib.asynccontextmanager
    async def lifespan(app):
        """Runs once before the first request and once after the last one: load the keys, connect to Redis,
        build the agent, and close everything on shutdown."""
        load_dotenv()
        app.state.keys = load_keys()
        async with contextlib.AsyncExitStack() as stack:
            client = redis
            if client is None:
                client = aioredis.from_url(os.getenv("REDIS_URL", REDIS_URL), decode_responses=True)
                stack.push_async_callback(client.aclose)
            app.state.redis = client
            app.state.limits = Limits.from_env(client)
            app.state.cache = AnswerCache(client, int(os.getenv("PROPDOC_CACHE_TTL", str(CACHE_TTL))))
            app.state.max_usd = LIMITS["max_usd"]  # what one request may reserve from a daily budget
            app.state.service = await AgentService.start(stack) if start else None
            yield

    app = FastAPI(title="PropDoc API", lifespan=lifespan,
                  description="Questions about buying a home in Poland, answered by the PropDoc agent from laws "
                              "and NBP reports, with citations. Not legal advice.")

    async def settle(reservation, cost):
        """Replace a budget reservation with the real cost of the request."""
        await app.state.limits.settle(reservation, cost)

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

    @app.post("/agent", response_model=AgentOut, responses=ERRORS)
    async def agent(body: AgentIn, admitted: Admitted, service: Service, cache: Cache):
        """Answer one question with the agent and return the answer, its sources, the tools it used and the cost."""
        client, reservation = admitted
        trace_id, started = uuid.uuid4().hex, time.perf_counter()
        key = cache_key(body.question, service.fingerprint())
        stored = await cache.get(key)
        if stored:
            await settle(reservation, 0.0)
            log.info("trace %s client %s: cache hit", trace_id, client)
            return from_cache(stored, trace_id, started)
        try:
            trace = await service.answer(body.question, max_usd=reservation.amount)
        except anthropic.APIError as e:
            await settle(reservation, 0.0)
            log.warning("trace %s client %s: %s", trace_id, client, model_error(e))
            raise HTTPException(502, model_error(e)) from None
        await settle(reservation, trace["usd"])
        answer = to_answer(trace, trace_id)
        if should_cache(trace):
            await cache.put(key, answer.model_dump(exclude={"trace_id", "cached"}))
        log.info("trace %s client %s: %s, $%.4f, %.1f s", trace_id, client, trace["stop"].split(":")[0],
                 trace["usd"], time.perf_counter() - started)
        return answer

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
        key = cache_key(body.question, service.fingerprint())
        stored = await cache.get(key)
        if stored:
            await settle(reservation, 0.0)
            log.info("trace %s client %s: cache hit (stream)", trace_id, client)
            answer = from_cache(stored, trace_id, started)
            yield ServerSentEvent(event="token", data={"step": 0, "text": answer.answer})
            yield ServerSentEvent(event="done", data=answer.model_dump())
            return
        queue = asyncio.Queue()

        async def on_event(event):
            """Hand one event of the agent to the generator below."""
            await queue.put(event)

        task = asyncio.create_task(service.answer(body.question, on_event=on_event, max_usd=reservation.amount))
        task.add_done_callback(lambda _: queue.put_nowait(None))  # the end of the events
        settled = False
        try:
            while (event := await queue.get()) is not None:
                kind = event.pop("type")
                yield ServerSentEvent(event=kind, data=event)
            try:
                trace = task.result()
            except anthropic.APIError as e:
                log.warning("trace %s client %s: %s", trace_id, client, model_error(e))
                yield ServerSentEvent(event="error", data={"detail": model_error(e), "trace_id": trace_id})
                return
            await settle(reservation, trace["usd"])
            settled = True
            answer = to_answer(trace, trace_id)
            if should_cache(trace):
                await cache.put(key, answer.model_dump(exclude={"trace_id", "cached"}))
            log.info("trace %s client %s: %s, $%.4f (stream)", trace_id, client, trace["stop"].split(":")[0],
                     trace["usd"])
            yield ServerSentEvent(event="done", data=answer.model_dump())
        finally:
            task.cancel()
            if not settled:  # an error or a client that left: the cost is unknown, give the reservation back
                await asyncio.shield(settle(reservation, 0.0))

    return app


app = create_app()
