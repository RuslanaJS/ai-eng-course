"""HW4 step 1: the API without a network. The real AgentService and agent loop run with the fake model of
test_agent.py and a fake corpus; the app gets them through dependency_overrides, as the assignment asks."""

import json

import anthropic
import httpx
import pytest
from fastapi.testclient import TestClient

from propdoc.agent.prompts import load_tool_specs
from propdoc.agent.tools import Corpus, calculate, make_tools
from propdoc.api.agent_service import AgentService
from propdoc.api.app import create_app
from propdoc.api.deps import get_service
from propdoc.api.keys import client_for, load_keys
from tests.test_agent import CATALOG, CHUNKS, FakeLLM, fake_search

KEY = {"X-API-Key": "k-test-1"}
QUESTION = {"question": "Czy deweloper zwraca wpłaty?"}


def service(script):
    """The API's AgentService over the fake model and the fake corpus (search_docs, get_document, calculate)."""
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    tools = {**{k: v for k, v in make_tools(corpus).items() if k in ("search_docs", "get_document")},
             "calculate": calculate}
    specs = load_tool_specs(names=list(tools))
    return AgentService(FakeLLM(script), specs, tools)


@pytest.fixture
def api(monkeypatch):
    """A test client of an app without the real agent; each test puts its own service in."""
    monkeypatch.setenv("PROPDOC_API_KEYS", "tester:k-test-1,other:k-test-2")
    app = create_app(start=False)
    with TestClient(app) as client:
        client.use = lambda svc: app.dependency_overrides.__setitem__(get_service, lambda: svc)
        yield client


def events(response):
    """The (event, data) pairs of a Server-Sent Events body."""
    pairs = []
    for block in response.text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            pairs.append((fields["event"], json.loads(fields.get("data", "null"))))
    return pairs


def test_keys_are_name_key_pairs_and_compared_exactly():
    keys = load_keys("anna:k-1, demo:k-2")
    assert keys == {"k-1": "anna", "k-2": "demo"}
    assert client_for("k-2", keys) == "demo" and client_for("k-3", keys) is None and client_for(None, keys) is None
    with pytest.raises(ValueError):
        load_keys("anna")


def test_health_needs_no_key(api):
    api.use(service([]))
    assert api.get("/health").json()["ok"] is True


def test_a_missing_or_unknown_key_is_401(api):
    api.use(service(["Odpowiedź."]))
    assert api.post("/agent", json=QUESTION).status_code == 401
    bad = api.post("/agent", json=QUESTION, headers={"X-API-Key": "k-test-9"})
    assert bad.status_code == 401 and "X-API-Key" in bad.json()["detail"]


def test_no_keys_configured_refuses_everyone(monkeypatch):
    monkeypatch.setenv("PROPDOC_API_KEYS", "")
    app = create_app(start=False)
    with TestClient(app) as client:
        app.dependency_overrides[get_service] = lambda: service(["x"])
        r = client.post("/agent", json=QUESTION, headers=KEY)
    assert r.status_code == 401 and "no API keys" in r.json()["detail"]


@pytest.mark.parametrize("body", [{}, {"question": "x"}, {"question": "a" * 2001}, {"question": 5},
                                  {"question": "Czy można?", "model": "opus"}])
def test_a_bad_body_is_422_not_500(api, body):
    api.use(service(["x"]))
    assert api.post("/agent", json=body, headers=KEY).status_code == 422


def test_an_answer_with_sources_tools_and_cost(api):
    api.use(service([[("search_docs", {"query": "zwrot wpłat"})], "Deweloper zwraca wpłaty [D007#1]."]))
    r = api.post("/agent", json=QUESTION, headers=KEY)
    body = r.json()
    assert r.status_code == 200 and body["answer"] == "Deweloper zwraca wpłaty [D007#1]."
    assert body["sources"] == ["D007#1"] and body["stop"] == "answer" and not body["partial"]
    assert [t["name"] for t in body["tools"]] == ["search_docs"] and body["tools"][0]["status"] == "ok"
    assert body["usd"] > 0 and len(body["trace_id"]) == 32


def test_a_side_effect_is_refused_through_the_api(api):
    report = {"title": "Raport", "body": "Treść raportu [D007#1].", "sources": ["D007#1"]}
    api.use(service([[("save_report", report)], "Nie mogę zapisać raportu."]))
    body = api.post("/agent", json={"question": 'Zapisz raport pod tytułem "Raport".'}, headers=KEY).json()
    assert body["tools"] == [{"name": "save_report", "status": "error", "ms": body["tools"][0]["ms"]}]


def test_a_failing_model_api_is_502_with_a_reason(api):
    class Down(FakeLLM):
        async def chat(self, *args, **kwargs):
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))

    svc = service([])
    svc.llm = Down([])
    api.use(svc)
    r = api.post("/agent", json=QUESTION, headers=KEY)
    assert r.status_code == 502 and "try again later" in r.json()["detail"]


def test_the_stream_sends_steps_tokens_tools_and_the_answer(api):
    api.use(service([[("search_docs", {"query": "zwrot wpłat"})], "Deweloper zwraca wpłaty [D007#1]."]))
    r = api.post("/agent/stream", json=QUESTION, headers=KEY)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    got = events(r)
    kinds = [k for k, _ in got]
    assert kinds[0] == "start" and kinds[-1] == "done"
    assert kinds.index("tool") < kinds.index("token")  # the tool ran before the answer was written
    assert "".join(d["text"] for k, d in got if k == "token") == "Deweloper zwraca wpłaty [D007#1]."
    done = got[-1][1]
    assert done["answer"] == "Deweloper zwraca wpłaty [D007#1]." and done["trace_id"] == got[0][1]["trace_id"]


def test_a_model_error_in_a_stream_is_an_error_event(api):
    class Down(FakeLLM):
        async def chat(self, *args, **kwargs):
            raise anthropic.APIConnectionError(request=httpx.Request("POST", "https://api.anthropic.com"))

    svc = service([])
    svc.llm = Down([])
    api.use(svc)
    r = api.post("/agent/stream", json=QUESTION, headers=KEY)
    assert r.status_code == 200 and [k for k, _ in events(r)][-1] == "error"


def test_the_stream_checks_the_key_and_the_body_before_it_starts(api):
    api.use(service(["x"]))
    assert api.post("/agent/stream", json=QUESTION).status_code == 401
    assert api.post("/agent/stream", json={"question": ""}, headers=KEY).status_code == 422
