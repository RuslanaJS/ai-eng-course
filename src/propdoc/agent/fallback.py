"""A second model for the time when the first one does not answer: Sonnet 4.6, then Haiku 4.5.

    request -> main model --ok--> reply
                  | a temporary failure (after one quick retry, see call())
                  v
               backup model --ok--> reply, marked with the model that wrote it and the reason
                  | a temporary failure too
                  v
               the error goes up: the API answers 503 with Retry-After (api/app.py)

What counts as temporary (is_temporary): a timeout, a lost connection, 5xx and 529 (overloaded), 429 (the two
models have rate limits of their own), and the same errors sent inside a stream that had begun with 200, which
the SDK never retries. A bad key or a bad request (400, 401, 403, 404) would fail on the backup too: it goes up.

The SDK's own retries are off: after a 429 it waits for as long as the retry-after header says, without a limit,
and a person waits with it. call() repeats a 5xx or a lost connection once after RETRY_WAIT; a timeout and a 429
go to the backup at once.

After a failure the main model is left alone for PAUSE seconds and every request goes straight to the backup,
so that not every client waits for the same timeout. When the pause ends, one request tries the main model
again while the others keep using the backup.

What it does not cover: both models are Anthropic's. If the whole provider is down, the backup fails as well.

If the main model had already streamed some text when it failed, on_text(None) tells the listener to drop it:
the backup writes its answer from the beginning.

To see it work: FAULTS=503@llm breaks the main model, FAULTS=503@llm,503@llm-backup both (also timeout, 429).

Who uses it: api/agent_service.py (the API and the worker; api/app.py and api/jobs.py take is_temporary() and
model_error()), agent/cli.py and agent/chat.py build it with
with_fallback(); agent_loop.run_agent() calls chat() and does not know that there are two models. The evals use
Claude directly, so that a score always belongs to one model.
"""

import asyncio
import logging
import time

import anthropic
import httpx2  # the HTTP client of the Anthropic SDK: a connection lost in a stream surfaces as its error

from .faults import Faults
from .llm import Claude

log = logging.getLogger("propdoc.agent.fallback")
BACKUP_MODEL = "claude-haiku-4-5"
PAUSE = 60  # seconds the main model is not called after a failure; also the Retry-After of the API's 503
TIMEOUT = 20.0  # seconds without any data from the API; the first token usually takes about 1 s
RETRY_WAIT = 1.0  # seconds before the one retry of a 5xx or a lost connection
URL = "https://api.anthropic.com/v1/messages"  # for the errors built here
MAIN, BACKUP = "llm", "llm-backup"  # the names of the two models in FAULTS
TEMPORARY = ("overloaded_error", "api_error", "timeout_error", "rate_limit_error")  # error types in a stream


def is_temporary(error):
    """True if another model, or the same one a minute later, may answer: see the module docstring."""
    if isinstance(error, (anthropic.APIConnectionError, httpx2.TransportError)):  # a timeout is one of them
        return True
    if not isinstance(error, anthropic.APIStatusError):
        return False
    if error.status_code >= 500 or error.status_code in (408, 429):
        return True
    body = error.body if isinstance(error.body, dict) else {}
    inner = body.get("error") if isinstance(body.get("error"), dict) else body
    return error.status_code == 200 and inner.get("type") in TEMPORARY


def describe(error):
    """The type and the HTTP status of an error, never its text (it may quote the request)."""
    status = getattr(error, "status_code", None)
    return f"{type(error).__name__}{f' {status}' if status else ''}"


def model_error(error):
    """What the client of the API is told about a failed model call, without the request details."""
    return f"the model API failed ({describe(error)}); try again later"


def injected(kind):
    """The exception the SDK would raise for an injected fault: timeout, 429 or 503."""
    request = httpx2.Request("POST", URL)
    if kind == "timeout":
        return anthropic.APITimeoutError(request=request)
    response = httpx2.Response(int(kind), request=request)
    cls = anthropic.RateLimitError if kind == "429" else anthropic.InternalServerError
    return cls(f"HTTP {kind} (injected)", response=response, body=None)


def quick(error):
    """True if the same model is worth one more try right away: a 5xx or a lost connection, but not a timeout
    (20 s are gone already) and not a 429 (the limit is still there a second later)."""
    return (is_temporary(error) and not isinstance(error, anthropic.APITimeoutError)
            and getattr(error, "status_code", None) not in (408, 429))


class FallbackLLM:
    """Two model clients behind one chat(). `model` is the main one: the cache key and the limits use it."""

    def __init__(self, main, backup, faults=None, pause=PAUSE, clock=time.monotonic, sleep=asyncio.sleep):
        """main, backup: llm.Claude or fakes; faults: faults.Faults to break them on purpose; clock: returns
        seconds, sleep: waits (tests replace both)."""
        self.main, self.backup, self.faults = main, backup, faults or Faults()
        self.pause, self.clock, self.sleep = pause, clock, sleep
        self.paused_until, self.reason = 0.0, None  # why the main model is paused

    @property
    def model(self):
        """The name of the main model."""
        return self.main.model

    async def close(self):
        """Close both clients."""
        await self.main.close()
        await self.backup.close()

    async def once(self, llm, name, *args, **kwargs):
        """One call of one of the models, or the fault injected for it. A connection lost in the middle of a
        stream becomes the SDK's own APIConnectionError, so callers know one family of errors."""
        kind = self.faults.take_named(name)
        if kind:
            raise injected(kind)
        try:
            return await llm.chat(*args, **kwargs)
        except httpx2.TimeoutException as e:
            raise anthropic.APITimeoutError(request=httpx2.Request("POST", URL)) from e
        except httpx2.TransportError as e:
            raise anthropic.APIConnectionError(request=httpx2.Request("POST", URL)) from e

    async def call(self, llm, name, args, final, on_text):
        """once(), repeated once after RETRY_WAIT if the failure was quick() and no text had been written."""
        written = False

        async def heard(text):
            """Pass the text on and remember that the listener has some."""
            nonlocal written
            written = True
            await on_text(text)

        for attempt in (1, 2):
            try:
                return await self.once(llm, name, *args, final=final, on_text=on_text and heard)
            except anthropic.APIError as e:
                if written:
                    await on_text(None)  # the listener drops what it has: whoever answers starts again
                if written or attempt == 2 or not quick(e):
                    raise
            await self.sleep(RETRY_WAIT)

    async def chat(self, system, messages, tools, final=False, on_text=None):
        """The same as llm.Claude.chat(), from the main model or, if it does not answer, from the backup.
        Reply.model names the model that answered; Reply.fallback is the failure of the main model (None: it
        answered itself)."""
        args = (system, messages, tools)
        if self.clock() >= self.paused_until:
            if self.reason:  # the pause is over: this request tries the main model, the others still wait
                self.paused_until = self.clock() + self.pause
            try:
                reply = await self.call(self.main, MAIN, args, final, on_text)
                if self.reason:
                    log.warning("%s answers again", self.main.model)
                self.paused_until, self.reason = 0.0, None
                return reply
            except anthropic.APIError as e:
                if not is_temporary(e):
                    raise
                self.paused_until, self.reason = self.clock() + self.pause, describe(e)
                log.warning("%s failed (%s): %s answers for the next %d s", self.main.model, self.reason,
                            self.backup.model, self.pause)
        reason = self.reason
        reply = await self.call(self.backup, BACKUP, args, final, on_text)
        reply.model, reply.fallback = self.backup.model, reason
        return reply


def with_fallback(model, client=None, backup=BACKUP_MODEL):
    """The model client for a person's question: `model` with the backup behind it, both on one SDK client.
    client: the AsyncAnthropic of the process, from make_client(); without it one is created and closed by
    close(). The backup as the main model has nothing behind it: it is returned as it is."""
    if model == backup:
        return Claude(model, client=client)
    main = Claude(model, client=client, timeout=TIMEOUT, max_retries=0)
    return FallbackLLM(main, Claude(backup, client=main.client), Faults.from_env())


def make_client():
    """The SDK client for with_fallback(): a short timeout and no retries of its own."""
    return anthropic.AsyncAnthropic(timeout=TIMEOUT, max_retries=0)
