"""HW4 widgets without a network: the spec, build() from price_stats results, and show_widget in the agent loop."""

import json

import pytest
from pydantic import ValidationError

from propdoc.agent.tools import Corpus, Reports, make_tools
from propdoc.widgets.spec import Widget, WidgetArgs, build
from tests.test_agent import CATALOG, CHUNKS, FakeLLM, agent, fake_search
from tests.test_prices import small_table


def result(metric="median_price_m2", market="secondary", rows=()):
    """A price_stats result as the trace keeps it (a tool record with the JSON text the model read)."""
    body = {"source": "GUS BDL", "what": "transaction prices", "licence": "CC BY 4.0", "attribution": "Źródło: GUS",
            "latest_quarter_in_source": "2025-Q4", "metric": metric, "unit": "PLN per m2", "market": market,
            "period": ["2025-Q4", "2025-Q4"], "missing": [],
            "rows": [{"ref": f"GUS:{c}:{q}:{market}", "city": c, "quarter": q, "value": v} for c, q, v in rows]}
    return {"name": "price_stats", "status": "ok", "result": json.dumps(body, ensure_ascii=False)}


TWO_CITIES = [result(rows=[("Warszawa", "2025-Q4", 15789.0), ("Łódź", "2025-Q4", 7710.0)])]
REFS = ["GUS:Warszawa:2025-Q4:secondary", "GUS:Łódź:2025-Q4:secondary"]


def test_every_value_comes_from_the_price_stats_result_by_its_ref():
    widget = build(WidgetArgs(type="bar", title="Rynek wtórny, IV kw. 2025", refs=REFS), TWO_CITIES)
    assert [(p.city, p.value, p.ref) for p in widget.points] == [
        ("Warszawa", 15789.0, REFS[0]), ("Łódź", 7710.0, REFS[1])]
    assert widget.market == "secondary" and widget.unit == "PLN per m2" and widget.attribution == "Źródło: GUS"


def test_a_ref_no_tool_returned_is_refused():
    with pytest.raises(ValueError, match="GUS:Kraków:2025-Q4:secondary"):
        build(WidgetArgs(type="bar", title="Trzy miasta", refs=[*REFS, "GUS:Kraków:2025-Q4:secondary"]), TWO_CITIES)


def test_the_metric_must_match_the_call_that_returned_the_ref():
    with pytest.raises(ValueError, match="mean_price_m2"):
        build(WidgetArgs(type="bar", title="Średnia", metric="mean_price_m2", refs=REFS), TWO_CITIES)


def test_failed_price_stats_calls_are_not_a_source():
    failed = [{**TWO_CITIES[0], "status": "schema_error"}]
    with pytest.raises(ValueError):
        build(WidgetArgs(type="bar", title="Rynek wtórny", refs=REFS), failed)


def test_the_type_must_fit_the_quarters():
    series = [result(rows=[("Poznań", "2025-Q3", 9000.0), ("Poznań", "2025-Q4", 9100.0)])]
    refs = ["GUS:Poznań:2025-Q3:secondary", "GUS:Poznań:2025-Q4:secondary"]
    assert build(WidgetArgs(type="line", title="Poznań, dwa kwartały", refs=refs), series).type == "line"
    with pytest.raises(ValueError, match="one quarter"):
        build(WidgetArgs(type="bar", title="Poznań", refs=refs), series)
    with pytest.raises(ValueError, match="two quarters"):
        build(WidgetArgs(type="line", title="Dwa miasta", refs=REFS), TWO_CITIES)


@pytest.mark.parametrize("bad", [{"refs": ["D009#93"]}, {"refs": [REFS[0], REFS[0]]}, {"refs": []},
                                 {"type": "pie"}, {"values": [1]}])
def test_arguments_the_model_may_not_send(bad):
    with pytest.raises(ValidationError):
        WidgetArgs.model_validate({"type": "bar", "title": "Tytuł", "refs": REFS, **bad})


def test_a_widget_spec_is_plain_json():
    widget = build(WidgetArgs(type="table", title="Tabela", refs=REFS), TWO_CITIES)
    assert Widget.model_validate_json(widget.model_dump_json()) == widget


# ---------------------------------------------------------------- in the agent loop

@pytest.fixture
def price_tools(tmp_path, monkeypatch):
    _, prices = small_table(tmp_path, monkeypatch)
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    return make_tools(corpus, Reports(tmp_path, conversation="c1"), prices=prices)


def test_show_widget_runs_in_the_loop_and_lands_in_the_trace(price_tools):
    refs = ["GUS:Kraków:2025-Q4:all", "GUS:Warszawa:2025-Q4:all"]
    llm = FakeLLM([[("price_stats", {"cities": ["Warszawa", "Kraków"], "from_quarter": "2025-Q4"})],
                   [("show_widget", {"type": "bar", "title": "IV kw. 2025", "refs": refs})],
                   "Warszawa [GUS:Warszawa:2025-Q4:all], Kraków [GUS:Kraków:2025-Q4:all]."])
    trace = agent(llm, price_tools)
    rows = {r["ref"]: r["value"] for r in json.loads(trace["tool_calls"][0]["result"])["rows"]}
    assert [c["status"] for c in trace["tool_calls"]] == ["ok", "ok"]
    assert {p["ref"]: p["value"] for p in trace["widget"]["points"]} == {r: rows[r] for r in refs}
    assert "shown to the user" in llm.seen[2]["last"]["content"][0]["content"]


def test_a_widget_before_price_stats_is_an_error_the_model_reads(price_tools):
    llm = FakeLLM([[("show_widget", {"type": "bar", "title": "Bez danych", "refs": ["GUS:Kraków:2025-Q4:all"]})],
                   "Nie mam danych."])
    trace = agent(llm, price_tools)
    assert trace["tool_calls"][0]["status"] == "error" and trace["widget"] is None
    reply = llm.seen[1]["last"]["content"][0]
    assert reply["is_error"] and "call price_stats" in reply["content"]
