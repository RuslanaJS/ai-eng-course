"""The connection to the model: one request to the Anthropic Messages API with tools, one Reply back.

Who uses it: agent/fallback.py puts two Claude() clients behind one (the API, the worker, cli.py, chat.py), the
evals create one Claude(); agent_loop.run_agent() awaits Claude.chat() once per step.
Tests use a fake object with the same async chat() method instead, so they need no key and no network.

The client is asynchronous (anthropic.AsyncAnthropic): while one request waits for the model, the same
process can serve other requests. A server creates one client at start-up and passes it in (`client=`), so
the connections to the API are reused; close() closes a client this object created itself.
"""

import time
from dataclasses import dataclass

import anthropic
from dotenv import load_dotenv

# The agent's model, chosen on 2026-11-29 from full runs of the task set: Sonnet 4.6 passed 31 of 31
# (warns about the injection, names conflicting sources, asks for a report title), Haiku 4.5 27 of 31 at a
# third of the price. The 5.5 models reject a non-default temperature, and we run at 0.
MODEL = "claude-sonnet-4-6"
PRICE = {"claude-haiku-4-5": (1.0, 5.0),  # USD per million input and output tokens
         "claude-sonnet-4-6": (3.0, 15.0)}  # the newest Sonnet that still accepts temperature 0
MAX_TOKENS = 1500  # output tokens per model call
FINAL_TOKENS = 1000  # output tokens of the last call after a limit; agent_loop keeps this much in reserve


CACHE_WRITE, CACHE_READ = 1.25, 0.1  # prompt cache prices as a share of the input price (5-minute cache)


def usd(model, tokens_in, tokens_out, cache_write=0, cache_read=0):
    """The cost of one call in USD from its token counts (0 for a model without a price).
    tokens_in is the whole prompt; cache_write and cache_read are the parts of it that were written to or
    read from the prompt cache, priced at CACHE_WRITE and CACHE_READ of the input price."""
    price_in, price_out = PRICE.get(model, (0.0, 0.0))
    plain = tokens_in - cache_write - cache_read
    prompt = plain + cache_write * CACHE_WRITE + cache_read * CACHE_READ
    return (prompt * price_in + tokens_out * price_out) / 1e6


@dataclass
class Reply:
    """One answer of the model: its content blocks (text and tool calls), why it stopped, and tokens."""

    blocks: list  # content blocks as plain dicts, exactly what goes back into `messages`
    stop_reason: str  # "end_turn" = finished, "tool_use" = wants tools, "max_tokens" = cut off
    tokens_in: int = 0  # the whole prompt: uncached + written to the cache + read from the cache
    tokens_out: int = 0
    cache_write: int = 0  # prompt tokens written to the prompt cache (cache_creation_input_tokens)
    cache_read: int = 0  # prompt tokens read from the prompt cache (cache_read_input_tokens)
    ms: int = 0  # time of the whole call
    ttft_ms: int | None = None  # time to the first generated token (text or tool arguments)
    model: str | None = None  # the model that answered, if it was not the main one (fallback.py)
    fallback: str | None = None  # why the main model did not answer, e.g. "OverloadedError 529"

    @property
    def text(self):
        """All text blocks joined: the answer, or the model's note before its tool calls."""
        return "\n".join(b["text"] for b in self.blocks if b["type"] == "text").strip()

    @property
    def calls(self):
        """The tool calls of this reply: blocks {type: tool_use, id, name, input}."""
        return [b for b in self.blocks if b["type"] == "tool_use"]


class Claude:
    """A thin wrapper over the async Anthropic SDK. The SDK itself retries 429/5xx of the API with backoff."""

    def __init__(self, model=MODEL, client=None, timeout=60.0, max_retries=3, cache=True):
        """Reads ANTHROPIC_API_KEY from .env. `client`: an AsyncAnthropic shared by the whole process (a
        server creates it once), or a fake SDK client in tests; without it this object creates its own.
        cache: use the prompt cache (see chat()); False only to measure the cost without it."""
        load_dotenv()
        self.model, self.cache = model, cache
        self.own_client = client is None
        self.client = client or anthropic.AsyncAnthropic(timeout=timeout, max_retries=max_retries)

    async def close(self):
        """Close the client if this object created it; a shared client is closed by whoever created it."""
        if self.own_client:
            await self.client.close()

    async def chat(self, system, messages, tools, final=False, on_text=None):
        """Send the conversation and the tool specs, return a Reply. final=True forbids tool calls
        (tool_choice none) and caps the output at FINAL_TOKENS: used for the last call after a limit, so the
        model must answer in text within the budget kept for it.
        on_text: an async function that gets every piece of text as the model writes it. The reply is
        always streamed, so that the time to the first token (ttft_ms) can be measured; the Reply is the
        same with or without on_text. If the caller is cancelled (the user closed the page), leaving the
        stream closes the connection to the API.
        Temperature 0 goes through extra_body because the SDK has no temperature argument.

        Prompt cache (self.cache): the request starts with the tool specs and the system prompt, the same
        for every call of a day (about 4.9k tokens, the cache needs 1024 on Sonnet 4.6). A breakpoint on the
        system prompt caches both; the top-level cache_control moves a second breakpoint to the end of the
        messages, so the next step of the same request reads the conversation so far from the cache too.
        A cache write costs 1.25x the input price and lives 5 minutes; a read costs 0.1x (llm.usd)."""
        if self.cache:
            system = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
        request = {"model": self.model, "max_tokens": FINAL_TOKENS if final else MAX_TOKENS, "system": system,
                   "messages": messages, "tools": tools,
                   "tool_choice": {"type": "none"} if final else {"type": "auto"},
                   "extra_body": {"temperature": 0}}
        if self.cache:
            request["cache_control"] = {"type": "ephemeral"}
        started = time.perf_counter()
        first = None
        async with self.client.messages.stream(**request) as stream:
            async for event in stream:
                if first is None and event.type == "content_block_delta":
                    first = time.perf_counter()
                if event.type == "text" and on_text is not None:
                    await on_text(event.text)
            response = await stream.get_final_message()
        usage = response.usage
        write, read = usage.cache_creation_input_tokens or 0, usage.cache_read_input_tokens or 0
        blocks = [b.model_dump(mode="json", exclude_none=True) for b in response.content]
        return Reply(blocks, response.stop_reason, usage.input_tokens + write + read, usage.output_tokens,
                     cache_write=write, cache_read=read, ms=round((time.perf_counter() - started) * 1000),
                     ttft_ms=None if first is None else round((first - started) * 1000))
