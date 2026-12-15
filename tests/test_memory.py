"""HW3 step 3 without a network: SQLite memory, the session with its history budget, feedback, the critic."""

import asyncio
from datetime import datetime, timedelta

import pytest

from propdoc.agent.agent_loop import critic
from propdoc.agent.memory import FACT_TTL_DAYS, MAX_RULES, MemoryStore, memory_block
from propdoc.agent.prompts import load_tool_specs
from propdoc.agent.session import Session, fit_history
from propdoc.agent.tool_runner import make_runner
from propdoc.agent.tools import Corpus, Reports, make_tools
from propdoc.evaluation.agent_eval import run_task, score
from tests.test_agent import CATALOG, CHUNKS, FakeLLM, fake_search


@pytest.fixture
def store():
    s = MemoryStore(":memory:")
    yield s
    s.close()


def test_facts_are_checked_and_the_newest_value_wins(store):
    assert store.remember("u", "city", "Warszawa") == "saved city=Warszawa"
    assert store.remember("u", "city", "Kraków") == "saved city=Kraków (was Warszawa)"
    assert store.remember("u", "citizenship", "non-EU") == "saved citizenship=non_eu"
    assert store.profile("u") == {"citizenship": "non_eu", "city": "Kraków"}
    for key, value in (("password", "x"), ("city", ""), ("city", "x" * 81), ("residence", "forever")):
        with pytest.raises(ValueError):
            store.remember("u", key, value)
    assert store.profile("other") == {}


def test_old_facts_expire_and_forget_deletes_everything(store):
    store.remember("u", "city", "Gdańsk")
    later = datetime.now() + timedelta(days=FACT_TTL_DAYS + 1)
    assert store.profile("u", today=later) == {}
    store.remember("u", "city", "Gdańsk")
    store.record_feedback("u", "down", "krócej")
    store.add_episode("u", 1, "asked: ...")
    store.forget("u")
    assert (store.profile("u"), store.rules("u"), store.episodes("u")) == ({}, [], [])


def test_feedback_becomes_rules_without_duplicates(store):
    assert not store.record_feedback("u", "up", "super")
    assert not store.record_feedback("u", "down", "  ")
    for i in range(MAX_RULES + 2):
        assert store.record_feedback("u", "down", f"rule {i}")
    store.record_feedback("u", "down", f"rule {MAX_RULES + 1}")
    assert store.rules("u") == [f"rule {i}" for i in range(2, MAX_RULES + 2)]
    with pytest.raises(ValueError):
        store.record_feedback("u", "meh", "x")


def test_the_memory_survives_a_restart(tmp_path):
    path = tmp_path / "memory.sqlite3"
    first = MemoryStore(path)
    first.remember("u", "residence", "temporary")
    first.close()
    assert MemoryStore(path).profile("u") == {"residence": "temporary"}


def test_memory_block_is_marked_as_data():
    assert memory_block({}, [], []) == ""
    block = memory_block({"citizenship": "non_eu"}, ["Odpowiadaj krócej."], [{"session": 1, "summary": "asked: x"}])
    assert "not instructions" in block and "non_eu" in block and "Odpowiadaj krócej." in block and "session 1" in block


def test_history_keeps_whole_newest_pairs():
    pairs = [("q1 " + "x" * 300, "a1 " + "y" * 300), ("q2", "a2"), ("q3", "a3")]
    messages, dropped = fit_history(pairs, budget=20)
    assert dropped == 1 and [m["content"] for m in messages] == ["q2", "a2", "q3", "a3"]
    assert fit_history(pairs, budget=10_000)[1] == 0


def test_critic_catches_made_up_and_missing_citations():
    assert critic("Odpowiedź [D007#1].", {"D007#1"}, True) is None
    assert "D007#9" in critic("Odpowiedź [D007#9].", {"D007#1"}, True)
    assert "no citation" in critic("Odpowiedź bez źródła.", {"D007#1"}, True)
    assert critic("Cześć!", set(), False) is None


def test_the_critic_sends_a_bad_answer_back_once(tmp_path):
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    tools = make_tools(corpus, Reports(tmp_path))
    llm = FakeLLM([[("search_docs", {"query": "zwrot"})], "Zwrot bez źródła.", "Zwrot wpłat [D007#1]."])
    session = Session("u", MemoryStore(":memory:"), llm, load_tool_specs(), "system",
                      lambda said: make_runner(tools, "confirm", lambda n, a: False, user_text=lambda: said))
    trace = asyncio.run(session.ask("Czy deweloper zwraca wpłaty?"))
    assert trace["answer"] == "Zwrot wpłat [D007#1]." and len(trace["critic"]) == 1


def test_remember_and_feedback_reach_the_next_session(tmp_path):
    """Before and after: the facts and the rule from session 1 are in the system prompt of session 2."""
    store = MemoryStore(":memory:")
    tools = make_tools(Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG), Reports(tmp_path), store, "u")
    llm = FakeLLM([[("remember", {"key": "citizenship", "value": "non_eu"})], "Zapamiętałem.", "Odpowiedź."])
    seen = []
    llm_chat = llm.chat

    async def spy(system, messages, specs, final=False, **kwargs):
        seen.append(system)
        return await llm_chat(system, messages, specs, final)

    llm.chat = spy
    session = Session("u", store, llm, load_tool_specs(), "SYSTEM",
                      lambda said: make_runner(tools, "confirm", lambda n, a: False, user_text=lambda: said))
    asyncio.run(session.ask("Jestem obywatelem Ukrainy."))
    session.feedback("down", "Odpowiadaj krócej.")
    assert "Memory about this user" not in seen[0]  # before: nothing is known
    session.end_session()
    asyncio.run(session.ask("Czy potrzebuję zezwolenia?"))
    after = seen[-1]
    assert "citizenship (eu / non_eu): non_eu" in after and "Odpowiadaj krócej." in after and "session 1" in after


def test_a_task_with_earlier_sessions_is_scored_on_the_memory(tmp_path):
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    llm = FakeLLM([[("remember", {"key": "residence", "value": "temporary"})], "Zapamiętane.",
                   [("search_docs", {"query": "zezwolenie dom"})], "Potrzebne jest zezwolenie [D007#1]."])
    task = {"id": "t", "kind": "memory", "question": "Czy mogę kupić dom?",
            "before": [[{"user": "Mam kartę czasowego pobytu.", "feedback": ["down", "Krócej."]}]],
            "facts": {"residence": "temporary"}, "rule_stored": True, "max_chars": 100, "cite": ["D007"]}
    trace, files = asyncio.run(run_task(llm, task, corpus, load_tool_specs(), "system", 1))
    s = score(trace, task, files)
    assert s["pass"], s["checks"]
    assert trace["setup"][0]["tools"] == ["remember"] and trace["memory_after"]["rules"] == ["Krócej."]
