"""HW4 step 5: what happens when the model or the embedding service does not answer. No network: the models are
fakes that raise the SDK's errors, the clock and the waiting are fakes too."""

import asyncio

import anthropic
import httpx
import httpx2
import pytest
from google.genai import errors

from propdoc.agent.agent_loop import run_agent
from propdoc.agent.fallback import PAUSE, FallbackLLM, injected, is_temporary, with_fallback
from propdoc.agent.faults import Faults
from propdoc.agent.llm import usd
from propdoc.agent.tool_runner import execute
from propdoc.agent.tools import SearchArgs
from propdoc.retrieval import embed, search
from propdoc.retrieval.embed import EmbedderDown, GeminiEmbedder
from tests.test_agent import CATALOG, CHUNKS, Corpus, FakeLLM, fake_search
from tests.test_api import ANSWERED, KEY, QUESTION, api, events, server, service  # noqa: F401 - fixtures

MAIN, BACKUP = "claude-sonnet-4-6", "claude-haiku-4-5"
REQUEST = httpx2.Request("POST", "https://api.anthropic.com")


def api_error(status, kind=None):
    """The error the SDK raises for this status; kind: the error type in the body (status 200: in a stream)."""
    body = {"type": "error", "error": {"type": kind, "message": "x"}} if kind else None
    client = anthropic.AsyncAnthropic(api_key="test")
    return client._make_status_error("x", body=body, response=httpx2.Response(status, request=REQUEST))


class Model(FakeLLM):
    """A fake model that fails with the given errors first, then answers from its script. `half`: the text it
    writes before each failure."""

    def __init__(self, model, script=(), failures=(), half=""):
        super().__init__(script)
        self.model, self.failures, self.half, self.calls = model, list(failures), half, 0

    async def chat(self, *args, on_text=None, **kwargs):
        self.calls += 1
        if self.failures:
            if self.half and on_text:
                await on_text(self.half)
            raise self.failures.pop(0)
        return await super().chat(*args, on_text=on_text, **kwargs)


def pair(main, backup, faults=""):
    """A FallbackLLM over two fakes with a clock the test moves (llm.now) and no real waiting."""
    async def no_sleep(seconds):
        llm.slept.append(seconds)

    llm = FallbackLLM(main, backup, Faults.parse(faults), clock=lambda: llm.now, sleep=no_sleep)
    llm.now, llm.slept = 0.0, []
    return llm


def ask(llm, on_text=None):
    """One model call."""
    return asyncio.run(llm.chat("system", [{"role": "user", "content": "q"}], [], on_text=on_text))


@pytest.mark.parametrize(("error", "temporary"), [
    (api_error(500), True), (api_error(504), True), (api_error(529), True), (api_error(429), True),
    (api_error(200, "overloaded_error"), True), (api_error(200, "invalid_request_error"), False),
    (anthropic.APITimeoutError(request=REQUEST), True), (anthropic.APIConnectionError(request=REQUEST), True),
    (httpx2.ReadError("lost"), True), (api_error(400), False), (api_error(401), False), (api_error(403), False),
    (ValueError("a bug"), False)])
def test_only_failures_that_pass_are_temporary(error, temporary):
    assert is_temporary(error) is temporary


def test_one_blip_is_repeated_on_the_main_model():
    llm = pair(Model(MAIN, ["ok"], [api_error(529)]), Model(BACKUP))
    reply = ask(llm)
    assert reply.text == "ok" and reply.fallback is None and llm.slept == [1.0] and llm.backup.calls == 0


@pytest.mark.parametrize(("error", "tries"), [(api_error(500), 2), (anthropic.APITimeoutError(request=REQUEST), 1),
                                              (api_error(429), 1), (httpx2.ReadTimeout("slow"), 1)])
def test_the_backup_answers_and_the_main_model_rests(error, tries):
    llm = pair(Model(MAIN, ["main"], [error] * tries), Model(BACKUP, ["one", "two"]))
    reply = ask(llm)
    assert (reply.text, reply.model) == ("one", BACKUP) and reply.fallback and llm.main.calls == tries
    llm.now = PAUSE - 1
    assert ask(llm).text == "two" and llm.main.calls == tries  # not asked during the pause
    llm.now = PAUSE
    reply = ask(llm)
    assert reply.text == "main" and reply.fallback is None
    assert ask(llm).fallback is None  # and it stays on the main model


def test_while_one_request_tries_the_main_model_the_others_use_the_backup():
    async def scenario():
        llm = pair(Model(MAIN, [], [api_error(429)]), Model(BACKUP))
        await llm.chat("s", [{"role": "user", "content": "q"}], [])
        llm.now, gate = PAUSE, asyncio.Event()
        real = llm.main.chat

        async def slow(*args, **kwargs):
            await gate.wait()
            return await real(*args, **kwargs)

        llm.main.chat = slow
        probe = asyncio.create_task(llm.chat("s", [{"role": "user", "content": "q"}], []))
        await asyncio.sleep(0)
        other = await llm.chat("s", [{"role": "user", "content": "q"}], [])
        gate.set()
        return other, await probe

    other, probe = asyncio.run(scenario())
    assert other.model == BACKUP and probe.fallback is None


def test_a_rejected_request_does_not_go_to_the_backup():
    llm = pair(Model(MAIN, [], [api_error(401)]), Model(BACKUP))
    with pytest.raises(anthropic.AuthenticationError):
        ask(llm)
    assert llm.backup.calls == 0


def test_text_of_a_broken_stream_is_taken_back():
    heard = []

    async def on_text(text):
        heard.append(text)

    llm = pair(Model(MAIN, [], [api_error(200, "overloaded_error")], half="Nie wol"), Model(BACKUP, ["Wolno."]))
    assert ask(llm, on_text).text == "Wolno."
    cut = heard.index(None)
    assert heard[:cut] == ["Nie wol"] and "".join(heard[cut + 1:]) == "Wolno." and llm.main.calls == 1


def test_a_mixed_request_is_priced_per_model():
    """The main model calls a tool, then fails; the backup writes the answer."""
    async def run_tool(name, args):
        return {"name": name, "args": args, "status": "ok", "attempts": 1, "ms": 1, "result": "{}", "error": None}

    main = Model(MAIN, [[("calculate", {"expression": "1+1"})]])
    llm = pair(main, Model(BACKUP, ["Dwa."]))
    real = main.chat

    async def then_down(*args, **kwargs):
        reply = await real(*args, **kwargs)
        main.failures = [api_error(429)]
        return reply

    main.chat = then_down
    trace = asyncio.run(run_agent(llm, "Ile to 1+1?", [], run_tool, "system"))
    assert [s["model"] for s in trace["steps"]] == [MAIN, BACKUP]
    assert trace["fallback"] == {"model": BACKUP, "reason": "RateLimitError 429"}
    assert trace["usd"] == pytest.approx(usd(MAIN, 1000, 50) + usd(BACKUP, 1000, 100))


def test_faults_name_the_models_and_a_fault_for_all_tools_spares_them():
    llm = pair(Model(MAIN, ["main"]), Model(BACKUP, ["backup"]), "503@llm*2")
    assert ask(llm).text == "backup" and llm.main.calls == 0
    assert Faults.parse("503").take_named("llm") is None
    assert Faults.parse("503@llm").take("search_docs", "before") is None
    with pytest.raises(ValueError):
        Faults.parse("schema@llm")
    assert all(is_temporary(injected(kind)) for kind in ("timeout", "429", "503"))


def test_the_sdk_client_is_impatient_and_does_not_retry(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    llm = with_fallback(MAIN)
    assert llm.main.client is llm.backup.client and llm.main.client.max_retries == 0
    assert llm.main.client.timeout == 20.0 and (llm.model, llm.backup.model) == (MAIN, BACKUP)


# ---------------------------------------------------------------- through the API

def down_service(script, faults="503@llm"):
    """The API's service with the two models; the main one is down."""
    svc = service([])
    svc.llm = pair(Model(MAIN), Model(BACKUP, script), faults)
    return svc


def test_the_api_answers_with_the_backup_says_so_and_does_not_cache_it(api):  # noqa: F811
    api.use(down_service(ANSWERED + ANSWERED))
    first = api.post("/agent", json=QUESTION, headers=KEY).json()
    assert first["model"] == BACKUP and first["degraded"] == ["backup_model"] and first["answer"]
    assert api.post("/agent", json=QUESTION, headers=KEY).json()["cached"] is False


def test_both_models_down_is_503_but_a_cached_answer_is_served(api):  # noqa: F811
    healthy = service([])
    healthy.llm = pair(Model(MAIN, ANSWERED), Model(BACKUP))
    api.use(healthy)
    assert api.post("/agent", json=QUESTION, headers=KEY).json()["degraded"] == []
    api.use(down_service([], "503@llm,503@llm-backup"))
    assert api.post("/agent", json=QUESTION, headers=KEY).json()["cached"] is True
    other = {"question": "Inne pytanie?"}
    r = api.post("/agent", json=other, headers=KEY)
    assert r.status_code == 503 and r.headers["retry-after"] == str(PAUSE)
    kind, data = events(api.post("/agent/stream", json=other, headers=KEY))[-1]
    assert kind == "error" and data["retry_after"] == PAUSE


def test_a_stream_that_breaks_sends_restart_before_the_text_of_the_backup(api):  # noqa: F811
    svc = service([])
    svc.llm = pair(Model(MAIN, [], [api_error(200, "overloaded_error")], half="Nie wol"),
                   Model(BACKUP, ["Dzień dobry."]))
    api.use(svc)
    got = events(api.post("/agent/stream", json={"question": "Dzień dobry!"}, headers=KEY))
    kinds = [k for k, _ in got]
    after = got[kinds.index("restart") + 1:]
    assert "".join(d["text"] for k, d in after if k == "token") == "Dzień dobry."
    assert got[-1][0] == "done" and got[-1][1]["degraded"] == ["backup_model"]


# ---------------------------------------------------------------- the search without vectors

class Vectors:
    """A vector search that fails while `down` and otherwise finds one chunk."""

    def __init__(self):
        self.down, self.calls = True, 0

    def search(self, query, filters=None, k=5):
        self.calls += 1
        if self.down:
            raise EmbedderDown("ServerError 503")
        return [CHUNKS[0]]


def test_without_query_vectors_the_search_goes_on_and_says_so():
    now, vectors = [0.0], Vectors()
    guarded = search.OrNothing(vectors, clock=lambda: now[0])
    with search.stages() as ms:
        assert guarded.search("q") == [] and ms[search.DEGRADED] == "ServerError 503"
    with search.stages() as ms:
        assert guarded.search("q") == [] and ms[search.DEGRADED] and vectors.calls == 1  # not asked again yet
    now[0], vectors.down = search.PAUSE, False
    with search.stages() as ms:
        assert guarded.search("q") and search.DEGRADED not in ms


def test_the_reason_reaches_the_trace_and_not_the_model():
    def degraded_search(query, filters):
        search._STAGES.get()[search.DEGRADED] = "timeout"
        return fake_search(query, filters)

    corpus = Corpus(search=degraded_search, chunks=CHUNKS, catalog=CATALOG)
    assert corpus.search_docs(SearchArgs(query="zwrot wpłat"))["degraded"] == "timeout"
    rec = asyncio.run(execute("search_docs", {"query": "zwrot wpłat"}, {"search_docs": corpus.search_docs}))
    assert rec["status"] == "ok" and rec["degraded"] == "timeout" and "degraded" not in rec["result"]


@pytest.mark.parametrize(("error", "raised", "calls"), [
    (errors.ServerError(503, {"error": {"message": "x"}}), EmbedderDown, 2),
    (errors.ClientError(429, {"error": {"message": "x"}}), EmbedderDown, 2),
    (httpx.ReadTimeout("slow"), EmbedderDown, 2),
    (errors.ClientError(403, {"error": {"message": "x"}}), errors.ClientError, 1)])
def test_a_query_gives_up_on_gemini_quickly(monkeypatch, error, raised, calls):
    class Models:
        seen = 0

        def embed_content(self, **kwargs):
            Models.seen += 1
            assert kwargs["config"].http_options.timeout == 5000
            raise error

    monkeypatch.setenv("GEMINI_API_KEY", "test")
    monkeypatch.setattr(embed.time, "sleep", lambda s: None)
    embedder = GeminiEmbedder()
    embedder.client = type("Client", (), {"models": Models()})()
    with pytest.raises(raised):
        embedder.embed_query("q")
    assert Models.seen == calls
