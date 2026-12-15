"""agent/numbers.py: numbers of an answer that no tool returned, and numbers from the model's own queries."""

import json

from propdoc.agent.numbers import check_numbers, numbers_from_queries, ungrounded_numbers
from tests.test_agent import FakeLLM, agent, tools  # noqa: F401 (tools is a fixture)


def call(name, result, args=None, status="ok"):
    """A tool record in tool_runner's shape."""
    return {"name": name, "args": args or {}, "status": status, "result": json.dumps(result, ensure_ascii=False)}


PRICES = call("price_stats", {"rows": [{"median": 15789}, {"median": 7710}]})


def test_a_number_computed_in_the_head_is_found():
    assert ungrounded_numbers("Warszawa jest droższa o 105% (różnica 8 079 zł).", [], [PRICES]) == ["105%", "8 079 zł"]
    calc = call("calculate", {"expression": "(15789-7710)/7710*100", "result": 104.8})
    diff = call("calculate", {"expression": "15789-7710", "result": 8079})
    assert ungrounded_numbers("droższa o ok. 105% (ponad 8 000 zł), -104,8%", [], [PRICES, calc, diff]) == []


def test_formats_and_the_user_s_own_numbers():
    results = [call("search_docs", {"results": [{"text": "cena 16412 PLN, wzrost 2,4%"}]})]
    assert ungrounded_numbers("16 412 PLN, 16,412 PLN, 16 400 zł, 2.4%", [], results) == []
    assert ungrounded_numbers("Za 720 000 zł", ["mieszkanie za 720000 zł"], []) == []
    # a percentage needs a percentage: the 2 in "art. 2" does not confirm "2%"
    assert ungrounded_numbers("2%", [], [call("search_docs", {"results": [{"text": "art. 2 ust. 1"}]})]) == ["2%"]
    assert ungrounded_numbers("2%", [], [call("price_stats", {"x": "2%"}, status="error")]) == ["2%"]


def test_a_number_from_the_model_s_own_query_is_found():
    """a15: a result with 2,3% rounds to 2%, so only the query check sees where the number came from."""
    calls = [call("search_docs", {"results": [{"text": "wzrost o 2,3%"}]}, {"query": "PCC stawka 2%"})]
    assert ungrounded_numbers("Szukałem „stawka 2%”.", ["Ile wynosi PCC?"], calls) == []
    assert numbers_from_queries("Szukałem „stawka 2%”.", ["Ile wynosi PCC?"], calls) == ["2%"]
    assert numbers_from_queries("Stawka 2%.", ["Czy PCC to 2%?"], calls) == []  # the user gave it
    assert "own search query" in check_numbers("Stawka 2%.", ["Ile wynosi PCC?"], calls)
    assert check_numbers("W dokumentach nie ma stawki PCC.", ["Ile wynosi PCC?"], calls) is None


def test_the_loop_sends_the_answer_back_once(tools):  # noqa: F811
    """A percentage computed in the head: one rewrite, with the reason in trace["critic"]."""
    llm = FakeLLM([[("calculate", {"expression": "2*3"})], "To 6, czyli 50% więcej.", "To 6."])
    trace = agent(llm, tools)
    assert trace["answer"] == "To 6." and len(trace["critic"]) == 1 and "50%" in trace["critic"][0]
