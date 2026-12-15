"""HW4 step 1: background jobs without a network. The endpoints put jobs into a fake queue; the job itself
(api/jobs.run_checklist) runs with the fake agent of test_api.py and fakeredis, including a run that stops
in the middle and is started again, as arq does after a worker restart."""

import asyncio

import fakeredis
import pytest
from fastapi.testclient import TestClient

from propdoc.api.app import create_app
from propdoc.api.cache import AnswerCache
from propdoc.api.deps import get_service
from propdoc.api.jobs import create_job, read_job, run_checklist
from propdoc.api.limits import Limits
from tests.test_api import ANSWERED, KEY, service

QUESTIONS = ["Czy deweloper zwraca wpłaty?", "Ile wynosi opłata rezerwacyjna?"]


class FakeQueue:
    """Records what the API puts in the queue instead of sending it to arq."""

    def __init__(self):
        self.jobs = []

    async def enqueue_job(self, name, *args, _job_id=None):
        self.jobs.append((name, args, _job_id))


@pytest.fixture
def server():
    return fakeredis.FakeServer()


@pytest.fixture
def api(monkeypatch, server):
    monkeypatch.setenv("PROPDOC_API_KEYS", "tester:k-test-1,other:k-test-2")
    monkeypatch.delenv("FAULTS", raising=False)
    queue = FakeQueue()
    app = create_app(start=False, redis=fakeredis.FakeAsyncRedis(server=server, decode_responses=True), queue=queue)
    app.dependency_overrides[get_service] = lambda: service(ANSWERED)
    with TestClient(app) as client:
        client.queue = queue
        yield client


def test_a_checklist_is_accepted_with_202_and_queued(api):
    r = api.post("/jobs/checklist", json={"questions": QUESTIONS}, headers=KEY)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    assert r.json()["status_url"] == f"/jobs/{job_id}"
    assert api.queue.jobs == [("buyer_checklist", (job_id,), job_id)]  # the job id is also arq's id: no duplicates
    state = api.get(f"/jobs/{job_id}", headers=KEY).json()
    assert state["status"] == "queued" and state["total"] == 2 and state["processed"] == 0


def test_a_job_is_visible_only_to_its_client(api):
    job_id = api.post("/jobs/checklist", json={"questions": QUESTIONS}, headers=KEY).json()["job_id"]
    assert api.get(f"/jobs/{job_id}", headers={"X-API-Key": "k-test-2"}).status_code == 404
    assert api.get("/jobs/nope", headers=KEY).status_code == 404
    assert api.get(f"/jobs/{job_id}").status_code == 401


@pytest.mark.parametrize("body", [{"questions": []}, {"questions": ["x"]}, {"questions": ["Czy?"] * 11}, {}])
def test_a_bad_checklist_is_422(api, body):
    assert api.post("/jobs/checklist", json=body, headers=KEY).status_code == 422


def run(coro):
    """Run one coroutine in a fresh event loop (the worker's side of the test)."""
    return asyncio.run(coro)


def worker_side(server, script):
    """What the worker holds: Redis, the agent, the cache and the limits."""
    redis = fakeredis.FakeAsyncRedis(server=server, decode_responses=True)
    return redis, service(script), AnswerCache(redis), Limits(redis)


def test_the_worker_answers_every_question_and_marks_the_job_done(server):
    redis, svc, cache, limits = worker_side(server, ANSWERED + ANSWERED)

    async def scenario():
        await create_job(redis, "j1", "tester", QUESTIONS)
        await run_checklist("j1", redis, svc, cache, limits)
        return await read_job(redis, "j1", "tester")

    job = run(scenario())
    assert job.status == "done" and job.processed == 2 and job.finished_at
    assert [i.status for i in job.items] == ["done", "done"] and job.items[0].answer.sources == ["D007#1"]
    assert job.usd > 0


def test_a_job_stopped_in_the_middle_continues_without_asking_again(server):
    """The worker stops after the first answer (arq then runs the job again): the second run asks the
    model only about the second question."""
    redis, svc, cache, limits = worker_side(server, ANSWERED)

    class Stop(Exception):
        pass

    answer = svc.answer
    calls = []

    async def stops_on_the_second(question, on_event=None, max_usd=None, watch=None):
        calls.append(question)
        if len(calls) == 2:
            raise Stop()  # the worker process ends here
        return await answer(question, on_event=on_event, max_usd=max_usd, watch=watch)

    svc.answer = stops_on_the_second

    async def first_run():
        await create_job(redis, "j2", "tester", QUESTIONS)
        with pytest.raises(Stop):
            await run_checklist("j2", redis, svc, cache, limits)
        return await read_job(redis, "j2", "tester")

    half = run(first_run())
    assert half.status == "running" and half.processed == 1
    spent_after_stop = float(fakeredis.FakeRedis(server=server).get(next(
        k for k in fakeredis.FakeRedis(server=server).keys("budget:*"))))
    assert spent_after_stop == pytest.approx(half.usd)  # the reservation of the cut question was given back

    redis, _, cache, limits = worker_side(server, [])  # a new worker process: its own Redis client
    again = service(ANSWERED)
    asked = []
    second_answer = again.answer

    async def record(question, on_event=None, max_usd=None, watch=None):
        asked.append(question)
        return await second_answer(question, on_event=on_event, max_usd=max_usd, watch=watch)

    again.answer = record

    async def second_run():
        await run_checklist("j2", redis, again, cache, limits)
        return await read_job(redis, "j2", "tester")

    done = run(second_run())
    assert done.status == "done" and done.processed == 2
    assert asked == [QUESTIONS[1]]  # the answered question was not asked again


def test_when_the_budget_runs_out_the_rest_is_marked_budget(server):
    redis, svc, cache, limits = worker_side(server, ANSWERED + ANSWERED)
    limits.daily_usd = 0.01  # less than one question needs

    async def scenario():
        await create_job(redis, "j3", "tester", QUESTIONS)
        await run_checklist("j3", redis, svc, cache, limits)
        return await read_job(redis, "j3", "tester")

    job = run(scenario())
    assert job.status == "done" and [i.status for i in job.items] == ["budget", "budget"]
    assert "daily budget" in job.items[0].detail and job.usd == 0


def test_a_repeated_question_in_a_checklist_comes_from_the_cache(server):
    redis, svc, cache, limits = worker_side(server, ANSWERED)

    async def scenario():
        await create_job(redis, "j4", "tester", [QUESTIONS[0], QUESTIONS[0].upper()])
        await run_checklist("j4", redis, svc, cache, limits)
        return await read_job(redis, "j4", "tester")

    job = run(scenario())
    assert [i.answer.cached for i in job.items] == [False, True] and len(svc.llm.seen) == 2


def test_the_worker_opens_and_closes_its_resources_from_different_tasks(monkeypatch, server):
    """arq calls startup() and shutdown() in two tasks; the MCP client must still close cleanly (the first
    live run failed here with "Attempted to exit cancel scope in a different task")."""
    from propdoc.agent.mcp_client import McpTools
    from propdoc.agent.tools import Corpus
    from propdoc.api import worker
    from propdoc.mcp_server.server import build_server
    from tests.test_agent import CATALOG, CHUNKS, fake_search

    async def fake_start(stack, *args, **kwargs):
        corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
        await stack.enter_async_context(McpTools(build_server(corpus)))
        return service(ANSWERED)

    monkeypatch.setattr(worker.AgentService, "start", fake_start)
    monkeypatch.setattr(worker.aioredis, "from_url",
                        lambda url, **kw: fakeredis.FakeAsyncRedis(server=server, decode_responses=True))

    async def lifecycle():
        ctx = {}
        await asyncio.create_task(worker.startup(ctx))
        assert ctx["service"] and ctx["limits"] and ctx["cache"]
        await asyncio.create_task(worker.shutdown(ctx))
        return ctx["resources"][0].done()

    assert run(lifecycle()) is True
