"""HW4 step 1: the API without a network. The real AgentService and agent loop run with the fake model of
test_agent.py and a fake corpus; the app gets them through dependency_overrides, as the assignment asks.
Redis is fakeredis: the same commands in memory, including MULTI/EXEC and INCRBYFLOAT."""

import json
import logging

import anthropic
import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from propdoc.agent.guards import Guard
from propdoc.agent.prompts import load_tool_specs
from propdoc.agent.tools import Corpus, calculate, make_tools
from propdoc.api.agent_service import AgentService
from propdoc.api.app import create_app
from propdoc.api.cache import cache_key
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
def server():
    """One in-memory Redis server for a test; server.connected = False makes it unreachable."""
    return fakeredis.FakeServer()


@pytest.fixture
def api(monkeypatch, server):
    """A test client of an app without the real agent and with fakeredis; each test puts its own service in."""
    monkeypatch.setenv("PROPDOC_API_KEYS", "tester:k-test-1,other:k-test-2")
    monkeypatch.delenv("FAULTS", raising=False)
    app = create_app(start=False, redis=fakeredis.FakeAsyncRedis(server=server, decode_responses=True))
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
    app = create_app(start=False, redis=fakeredis.FakeAsyncRedis(decode_responses=True))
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


def test_a_model_api_that_is_down_is_503_with_retry_after_and_a_rejected_request_502(api):
    request = httpx.Request("POST", "https://api.anthropic.com")

    class Down(FakeLLM):
        async def chat(self, *args, **kwargs):
            raise self.error

    svc = service([])
    svc.llm = Down([])
    api.use(svc)
    svc.llm.error = anthropic.APIConnectionError(request=request)
    r = api.post("/agent", json=QUESTION, headers=KEY)
    assert r.status_code == 503 and r.headers["retry-after"] == "60" and "try again later" in r.json()["detail"]
    svc.llm.error = anthropic.AuthenticationError("secret", response=httpx.Response(401, request=request), body=None)
    r = api.post("/agent", json=QUESTION, headers=KEY)
    assert r.status_code == 502 and "retry-after" not in r.headers and "secret" not in r.text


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


# ---------------------------------------------------------------- cache

ANSWERED = [[("search_docs", {"query": "zwrot wpłat"})], "Deweloper zwraca wpłaty [D007#1]."]


def test_the_same_question_is_answered_once_then_from_the_cache(api):
    svc = service(ANSWERED)
    api.use(svc)
    first = api.post("/agent", json=QUESTION, headers=KEY).json()
    again = api.post("/agent", json={"question": "  czy DEWELOPER   zwraca wpłaty? "}, headers=KEY).json()
    assert not first["cached"] and first["usd"] > 0
    assert again["cached"] and again["usd"] == 0 and again["answer"] == first["answer"]
    assert again["trace_id"] != first["trace_id"] and len(svc.llm.seen) == 2  # the model was not called again


def test_a_changed_prompt_or_model_misses_the_cache(api):
    svc = service(ANSWERED + ANSWERED)
    api.use(svc)
    api.post("/agent", json=QUESTION, headers=KEY)
    svc.system = "agent_system_v3"  # another prompt version
    assert api.post("/agent", json=QUESTION, headers=KEY).json()["cached"] is False


def test_errors_and_cut_answers_are_not_cached(api, monkeypatch):
    svc = service([[("search_docs", {"query": "x", "k": 99})], "Nie udało się.", "Druga odpowiedź."])
    api.use(svc)
    assert api.post("/agent", json=QUESTION, headers=KEY).json()["tools"][0]["status"] == "error"
    assert api.post("/agent", json=QUESTION, headers=KEY).json()["cached"] is False
    monkeypatch.setenv("FAULTS", "503@search_docs")
    svc = service(ANSWERED)
    api.use(svc)
    assert api.post("/agent", json={"question": "Inne pytanie?"}, headers=KEY).json()["cached"] is False


def test_a_cached_answer_streams_as_one_token_and_done(api):
    api.use(service(ANSWERED))
    api.post("/agent", json=QUESTION, headers=KEY)
    got = events(api.post("/agent/stream", json=QUESTION, headers=KEY))
    assert [k for k, _ in got] == ["start", "token", "done"] and got[-1][1]["cached"] is True


def test_the_cache_key_holds_what_the_answer_depends_on():
    from propdoc.api.cache import cache_key, normalise, should_cache
    assert normalise(" Czy  MOGĘ\tkupić? ") == "czy mogę kupić?"
    fp = {"model": "m", "system": "s", "tools": "t", "corpus": "c", "groups": "public"}
    assert cache_key("Czy mogę?", fp) == cache_key("czy  mogę?", fp)
    assert cache_key("Czy mogę?", fp) != cache_key("Czy mogę?", {**fp, "corpus": "c2"})
    ok = {"stop": "answer", "partial": False, "answer": "Tak [D001#1].", "tool_calls": [{"status": "ok"}],
          "fallback": None}
    assert should_cache(ok)
    assert not should_cache({**ok, "partial": True, "stop": "max_usd: ..."})
    assert not should_cache({**ok, "tool_calls": [{"status": "unavailable"}]})
    assert not should_cache({**ok, "tool_calls": [{"status": "ok", "degraded": "timeout"}]})
    assert not should_cache({**ok, "fallback": {"model": "claude-haiku-4-5", "reason": "APITimeoutError"}})


# ---------------------------------------------------------------- rate limit and budget

def test_over_the_request_limit_is_429_with_retry_after(api):
    api.use(service(ANSWERED * 5))
    api.app.state.limits.per_minute = 2
    codes = [api.post("/agent", json=QUESTION, headers=KEY).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
    r = api.post("/agent", json=QUESTION, headers=KEY)
    assert 1 <= int(r.headers["Retry-After"]) <= 60 and "requests a minute" in r.json()["detail"]
    assert api.post("/agent", json=QUESTION, headers={"X-API-Key": "k-test-2"}).status_code == 200  # per key


def test_the_daily_budget_is_reserved_then_settled_to_the_real_cost(api, server):
    from datetime import UTC, datetime
    api.use(service(ANSWERED))
    body = api.post("/agent", json=QUESTION, headers=KEY).json()
    day = datetime.now(UTC).date().isoformat()
    spent = float(fakeredis.FakeRedis(server=server).get(f"budget:tester:{day}"))
    assert spent == pytest.approx(body["usd"])  # the 0.15 reserved before the run became the real cost


def test_an_exhausted_budget_is_429_until_midnight(api):
    api.use(service(ANSWERED))
    api.app.state.limits.daily_usd = 0.03
    first = api.post("/agent", json=QUESTION, headers=KEY)  # may spend up to 0.03: the agent's budget is cut to it
    assert first.status_code == 200 and first.json()["usd"] <= 0.03
    api.app.state.limits.daily_usd = 0.01  # less than a request needs is left
    r = api.post("/agent", json={"question": "Inne pytanie?"}, headers=KEY)
    assert r.status_code == 429 and "daily budget" in r.json()["detail"] and int(r.headers["Retry-After"]) > 0


def test_the_agent_gets_the_reserved_amount_as_its_budget(api):
    seen = {}
    svc = service(ANSWERED)
    answer = svc.answer

    async def spy(question, on_event=None, max_usd=None, propose=None, guard=None, watch=None):
        seen["max_usd"] = max_usd
        return await answer(question, on_event=on_event, max_usd=max_usd, propose=propose)

    svc.answer = spy
    api.use(svc)
    api.app.state.limits.daily_usd = 0.05
    api.post("/agent", json=QUESTION, headers=KEY)
    assert seen["max_usd"] == pytest.approx(0.05)


def test_without_redis_requests_are_refused_not_unlimited(api, server):
    api.use(service(ANSWERED))
    server.connected = False
    r = api.post("/agent", json=QUESTION, headers=KEY)
    assert r.status_code == 503 and r.headers["Retry-After"] == "30"
    assert api.get("/health").json()["redis"] is False


def test_seconds_to_midnight():
    from datetime import UTC, datetime

    from propdoc.api.limits import seconds_to_midnight
    assert seconds_to_midnight(datetime(2026, 12, 5, 23, 59, 30, tzinfo=UTC)) == 30


def test_a_widget_comes_as_an_event_and_with_the_answer(api, tmp_path, monkeypatch):
    from tests.test_prices import small_table
    _, prices = small_table(tmp_path, monkeypatch)
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    tools = {k: v for k, v in make_tools(corpus, prices=prices).items() if k in ("price_stats", "show_widget")}
    refs = ["GUS:Kraków:2025-Q4:all", "GUS:Warszawa:2025-Q4:all"]
    script = [[("price_stats", {"cities": ["Warszawa", "Kraków"], "from_quarter": "2025-Q4"})],
              [("show_widget", {"type": "bar", "title": "IV kw. 2025", "refs": refs})],
              "Warszawa [GUS:Warszawa:2025-Q4:all], Kraków [GUS:Kraków:2025-Q4:all]."]
    api.use(AgentService(FakeLLM(script), load_tool_specs(names=list(tools)), tools))
    got = events(api.post("/agent/stream", json={"question": "Porównaj Warszawę i Kraków"}, headers=KEY))
    widget = next(d["widget"] for k, d in got if k == "widget")
    assert sorted(p["ref"] for p in widget["points"]) == refs
    assert got[-1][1]["widget"] == widget  # the done event carries the same widget, and the cache keeps it



def reporting_service(tmp_path, script):
    """The service with save_report offered, as in the API (the runner never calls it: the guard proposes it)."""
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    tools = {**{k: v for k, v in make_tools(corpus).items() if k == "search_docs"}, "save_report": None}
    return AgentService(FakeLLM(script), load_tool_specs(names=list(tools)), tools)


SAVE = {"question": 'Zapisz odpowiedź jako raport pod tytułem "Zwrot wpłat".'}
REPORT = {"title": "Zwrot wpłat", "body": "Deweloper zwraca wpłaty [D007#1].", "sources": ["D007#1"]}


def test_a_report_waits_for_approval_and_runs_once(api, tmp_path):
    api.app.state.actions.reports = tmp_path
    script = [[("search_docs", {"query": "zwrot wpłat"})], [("save_report", REPORT)],
              "Raport czeka na Twoje zatwierdzenie [D007#1]."]
    api.use(reporting_service(tmp_path, script))
    body = api.post("/agent", json=SAVE, headers=KEY).json()
    action = body["pending_action"]
    assert action["tool"] == "save_report" and action["title"] == "Zwrot wpłat"
    assert [t["status"] for t in body["tools"]] == ["ok", "blocked"] and not list(tmp_path.rglob("*.md"))
    assert api.post(f"/actions/{action['id']}/approve", headers={"X-API-Key": "k-test-2"}).status_code == 404
    first = api.post(f"/actions/{action['id']}/approve", headers=KEY).json()
    again = api.post(f"/actions/{action['id']}/approve", headers=KEY).json()
    assert first["state"] == "done" and first["result"]["status"] == "saved" and again == first
    assert len(list((tmp_path / "tester").glob("*.md"))) == 1
    assert api.post(f"/actions/{action['id']}/reject", headers=KEY).status_code == 409


def test_a_rejected_action_never_runs(api, tmp_path):
    api.app.state.actions.reports = tmp_path
    api.use(reporting_service(tmp_path, [[("save_report", REPORT)], "Czeka na zatwierdzenie."]))
    action = api.post("/agent", json=SAVE, headers=KEY).json()["pending_action"]
    assert api.post(f"/actions/{action['id']}/reject", headers=KEY).json()["state"] == "rejected"
    assert api.post(f"/actions/{action['id']}/approve", headers=KEY).status_code == 409
    assert not list(tmp_path.rglob("*.md"))


def test_a_title_the_user_did_not_give_is_not_even_proposed(api, tmp_path):
    api.use(reporting_service(tmp_path, [[("save_report", REPORT)], "Podaj tytuł raportu."]))
    body = api.post("/agent", json={"question": "Zapisz to jako raport."}, headers=KEY).json()
    assert body["pending_action"] is None and body["tools"][0]["status"] == "blocked"


def test_the_page_is_served_without_a_key(api):
    r = api.get("/")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "/agent/stream" in r.text and "/actions/" in r.text


def test_me_names_the_client_of_a_key(api):
    assert api.get("/me", headers=KEY).json() == {"client": "tester"}
    assert api.get("/me", headers={"X-API-Key": "nope"}).status_code == 401


# ---------------------------------------------------------------- personal data (HW4 step 3)

PHONE, TAX = "+380 67 123 45 67", "3184710691"
PII_QUESTION = f"Mój telefon {PHONE}, ІПН {TAX}. Czy deweloper zwraca wpłaty?"


def test_model_trace_and_log_see_only_placeholders_the_user_sees_the_values(api, server, caplog):
    """The lesson's check: a question with +380 and a tax number -> the model, the trace, the cache and the
    logs have only placeholders; the answer to the client has the client's own data."""
    svc = service([[("search_docs", {"query": "zwrot wpłat"})], "Oddzwonimy na <PHONE_1>. Tak [D007#1]."])
    api.use(svc)
    with caplog.at_level(logging.INFO, logger="propdoc.api"):
        r = api.post("/agent", json={"question": PII_QUESTION}, headers=KEY)
    assert r.status_code == 200
    assert PHONE in r.json()["answer"] and "<PHONE_1>" not in r.json()["answer"]
    sent = json.dumps(svc.llm.seen, ensure_ascii=False)
    assert PHONE not in sent and TAX not in sent and "<PHONE_1>" in sent
    stored = fakeredis.FakeRedis(server=server, decode_responses=True).get(
        cache_key(Guard().mask(PII_QUESTION), svc.fingerprint()))
    assert stored and PHONE not in stored and "<PHONE_1>" in stored
    assert PHONE not in caplog.text and TAX not in caplog.text


@pytest.mark.parametrize(("path", "body"), [("/agent", {"q": 1}), ("/agent/stream", {"question": ""}),
                                            ("/jobs/checklist", {"questions": []})])
def test_a_bad_body_costs_no_budget(api, server, path, body):
    """FastAPI runs admit() (which reserves the budget) before it refuses the body, so the reservation must be
    given back: otherwise seven typos would lock a key until midnight."""
    api.use(service(["x"]))
    assert api.post(path, json=body, headers=KEY).status_code == 422
    redis = fakeredis.FakeRedis(server=server)
    budgets = redis.keys("budget:tester:*")
    assert len(budgets) == 1 and float(redis.get(budgets[0])) == 0
