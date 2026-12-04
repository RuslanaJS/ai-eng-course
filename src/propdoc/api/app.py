"""The PropDoc API: the agent of HW3 over HTTP, as JSON or as a stream of events.

    make api                                   # http://127.0.0.1:8000, documentation on /docs
    curl -s localhost:8000/agent -H "X-API-Key: $KEY" -H "Content-Type: application/json" \
         -d '{"question": "Czy obywatel Ukrainy potrzebuje zezwolenia na zakup mieszkania?"}'
    curl -N localhost:8000/agent/stream -H "X-API-Key: $KEY" -H "Content-Type: application/json" -d '{...}'

Endpoints:
    GET  /health         is the process up, which model, is the MCP server connected (no key)
    POST /agent          one question -> schemas.AgentOut (JSON)
    POST /agent/stream   the same question as Server-Sent Events: step, token, tool, critic, limit, then
                         done (the AgentOut) or error

How a request goes: FastAPI validates the body (422 if it does not fit schemas.AgentIn), deps.require_key
checks the key (401), deps.get_service hands over the AgentService, which runs the agent loop. An error of
the model API becomes 502 with a reason, never a bare 500. In a stream the status 200 is already sent when
an error happens, so the error is an event instead.

What lives for the whole process (created once in lifespan(), closed on shutdown): the API keys, the
AsyncAnthropic client and the MCP connection, inside AgentService. Nothing blocking runs inside the
endpoints: the model and the MCP server are awaited, ordinary tools run in worker threads.

Who uses it: `make api` (uvicorn propdoc.api.app:app); tests build their own app with create_app(start=False).
"""

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import AsyncIterable
from typing import Annotated

import anthropic
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException
from fastapi.sse import EventSourceResponse, ServerSentEvent

from ..agent.llm import MODEL
from .agent_service import AgentService, to_answer
from .deps import get_service, require_key
from .keys import load_keys
from .schemas import AgentIn, AgentOut, ErrorOut

log = logging.getLogger("propdoc.api")
Client = Annotated[str, Depends(require_key)]  # the caller's name; 401 before the endpoint runs
Service = Annotated[AgentService, Depends(get_service)]
ERRORS = {401: {"model": ErrorOut}, 502: {"model": ErrorOut}}


def model_error(e):
    """A short reason for a failed model call, without the request details."""
    status = getattr(e, "status_code", None)
    return f"the model API failed ({type(e).__name__}{f' {status}' if status else ''}); try again later"


def create_app(start=True):
    """Build the FastAPI application. start=False skips the agent and the MCP connection in the lifespan:
    tests use it and put a fake service in with dependency_overrides."""

    @contextlib.asynccontextmanager
    async def lifespan(app):
        """Runs once before the first request and once after the last one: load the keys, build the agent,
        and close its client and connection on shutdown."""
        load_dotenv()
        app.state.keys = load_keys()
        async with contextlib.AsyncExitStack() as stack:
            app.state.service = await AgentService.start(stack) if start else None
            yield

    app = FastAPI(title="PropDoc API", lifespan=lifespan,
                  description="Questions about buying a home in Poland, answered by the PropDoc agent from laws "
                              "and NBP reports, with citations. Not legal advice.")

    @app.get("/health")
    async def health(service: Service):
        """Is the API up: the model and whether the agent (with its MCP connection) is ready."""
        return {"ok": True, "model": getattr(getattr(service, "llm", None), "model", MODEL),
                "agent": service is not None}

    @app.post("/agent", response_model=AgentOut, responses=ERRORS)
    async def agent(body: AgentIn, client: Client, service: Service):
        """Answer one question with the agent and return the answer, its sources, the tools it used and the cost."""
        trace_id, started = uuid.uuid4().hex, time.perf_counter()
        try:
            trace = await service.answer(body.question)
        except anthropic.APIError as e:
            log.warning("trace %s client %s: %s", trace_id, client, model_error(e))
            raise HTTPException(502, model_error(e)) from None
        log.info("trace %s client %s: %s, $%.4f, %.1f s", trace_id, client, trace["stop"].split(":")[0],
                 trace["usd"], time.perf_counter() - started)
        return to_answer(trace, trace_id)

    @app.post("/agent/stream", response_class=EventSourceResponse, responses=ERRORS)
    async def agent_stream(body: AgentIn, client: Client, service: Service) -> AsyncIterable[ServerSentEvent]:
        """The same answer as /agent, as Server-Sent Events while the agent works. The agent runs in its own
        task and puts its events into a queue; this generator sends them on. If the client goes away, the
        generator is cancelled and cancels the agent, which closes the stream from the model API."""
        trace_id = uuid.uuid4().hex
        queue = asyncio.Queue()

        async def on_event(event):
            """Hand one event of the agent to the generator below."""
            await queue.put(event)

        task = asyncio.create_task(service.answer(body.question, on_event=on_event))
        task.add_done_callback(lambda _: queue.put_nowait(None))  # the end of the events
        try:
            yield ServerSentEvent(event="start", data={"trace_id": trace_id})
            while (event := await queue.get()) is not None:
                kind = event.pop("type")
                yield ServerSentEvent(event=kind, data=event)
            try:
                trace = task.result()
            except anthropic.APIError as e:
                log.warning("trace %s client %s: %s", trace_id, client, model_error(e))
                yield ServerSentEvent(event="error", data={"detail": model_error(e), "trace_id": trace_id})
                return
            log.info("trace %s client %s: %s, $%.4f (stream)", trace_id, client, trace["stop"].split(":")[0],
                     trace["usd"])
            yield ServerSentEvent(event="done", data=to_answer(trace, trace_id).model_dump())
        finally:
            task.cancel()

    return app


app = create_app()
