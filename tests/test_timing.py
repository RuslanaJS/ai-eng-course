"""Stage timings and prompt cache accounting: llm.Claude.chat (with a fake streaming SDK client),
llm.usd, agent_loop.timing, the search stage timers and how tool_runner moves them into the trace.
No network and no model."""

import asyncio
from types import SimpleNamespace

from propdoc.agent import llm
from propdoc.agent.agent_loop import timing
from propdoc.agent.tool_runner import execute
from propdoc.agent.tools import STAGES_KEY, SearchArgs
from propdoc.retrieval.search import stages, timed


class FakeStream:
    """What client.messages.stream() returns: an async context manager that yields events and then
    gives the final message."""

    def __init__(self, events, message):
        """events: objects with .type (and .text for "text"); message: the final message."""
        self.events, self.message = events, message

    async def __aenter__(self):
        """Enter the stream."""
        return self

    async def __aexit__(self, *exc):
        """Leave the stream."""

    def __aiter__(self):
        """Iterate over the events."""
        return self._gen()

    async def _gen(self):
        """Yield the events with a tiny pause, like a network stream."""
        for e in self.events:
            await asyncio.sleep(0.001)
            yield e

    async def get_final_message(self):
        """The final message of the stream."""
        return self.message


def fake_client(usage):
    """An SDK client whose messages.stream() streams 'Hi' and ends with this usage."""
    message = SimpleNamespace(content=[SimpleNamespace(model_dump=lambda **k: {"type": "text", "text": "Hi"})],
                              stop_reason="end_turn", usage=SimpleNamespace(**usage))
    events = [SimpleNamespace(type="message_start"), SimpleNamespace(type="content_block_start"),
              SimpleNamespace(type="content_block_delta"), SimpleNamespace(type="text", text="Hi"),
              SimpleNamespace(type="message_stop")]
    return SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: FakeStream(events, message)))


def test_chat_counts_cache_tokens_and_time():
    """tokens_in is the whole prompt; the cache parts and the timings are kept apart."""
    client = fake_client({"input_tokens": 100, "output_tokens": 7, "cache_creation_input_tokens": 2000,
                          "cache_read_input_tokens": 3000})
    seen = []

    async def on_text(t):
        """Collect streamed text."""
        seen.append(t)

    reply = asyncio.run(llm.Claude(client=client).chat("sys", [], [], on_text=on_text))
    assert reply.text == "Hi" and seen == ["Hi"]
    assert (reply.tokens_in, reply.cache_write, reply.cache_read) == (5100, 2000, 3000)
    assert reply.ttft_ms is not None and reply.ms >= reply.ttft_ms


def test_chat_without_listener_still_measures():
    """No on_text: the reply is the same and the time to first token is still measured."""
    client = fake_client({"input_tokens": 10, "output_tokens": 1, "cache_creation_input_tokens": None,
                          "cache_read_input_tokens": None})
    reply = asyncio.run(llm.Claude(client=client).chat("sys", [], []))
    assert reply.tokens_in == 10 and reply.cache_read == 0 and reply.ttft_ms is not None


def test_usd_prices_cache_reads_and_writes():
    """A cache write costs 1.25x the input price, a read 0.1x."""
    model = "claude-sonnet-4-6"
    assert llm.usd(model, 1_000_000, 0) == 3.0
    assert abs(llm.usd(model, 1_000_000, 0, cache_write=1_000_000) - 3.75) < 1e-9
    assert abs(llm.usd(model, 1_000_000, 0, cache_read=1_000_000) - 0.3) < 1e-9


def test_timing_splits_the_request():
    """Model and tool time, search stages summed over calls, the rest as other."""
    trace = {"seconds": 5.0, "steps": [{"ms": 2000, "ttft_ms": 900}, {"ms": 1500}],
             "tool_calls": [{"ms": 800, "stages_ms": {"embed": 300.4, "rerank": 200}},
                            {"ms": 400, "stages_ms": {"embed": 100, "bm25": 5}}, {"ms": 50}]}
    t = timing(trace)
    assert (t["model"], t["tools"], t["other"]) == (3500, 1250, 250)
    assert t["search"] == {"embed": 400, "rerank": 200, "bm25": 5}
    assert t["first_call_ttft"] == 900


def test_stage_timers_only_inside_the_block():
    """timed() records into the open stages() dict and does nothing outside it."""
    with timed("embed"):
        pass
    with stages() as ms:
        with timed("embed"):
            pass
        with timed("embed"):
            pass
    assert set(ms) == {"embed"} and ms["embed"] >= 0


def test_runner_moves_stages_to_the_record():
    """The model never reads the stage timings; the trace record keeps them."""
    async def search_docs(args):
        """A fake search_docs with stage timings."""
        return {"results": [], STAGES_KEY: {"embed": 12.0}}

    rec = asyncio.run(execute("search_docs", {"query": "test"}, {"search_docs": search_docs}))
    assert rec["status"] == "ok" and STAGES_KEY not in rec["result"]
    assert rec["stages_ms"] == {"embed": 12.0}
    assert SearchArgs(query="ab").k >= 1


def test_prompt_cache_breakpoints():
    """With the cache on, the system prompt carries a breakpoint and the request one at the top level;
    with it off, the request is plain."""
    sent = []
    client = fake_client({"input_tokens": 1, "output_tokens": 1, "cache_creation_input_tokens": 0,
                          "cache_read_input_tokens": 0})
    stream = client.messages.stream
    client.messages.stream = lambda **kw: (sent.append(kw), stream(**kw))[1]
    asyncio.run(llm.Claude(client=client).chat("sys", [], []))
    asyncio.run(llm.Claude(client=client, cache=False).chat("sys", [], []))
    on, off = sent
    assert on["system"] == [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]
    assert on["cache_control"] == {"type": "ephemeral"}
    assert off["system"] == "sys" and "cache_control" not in off
