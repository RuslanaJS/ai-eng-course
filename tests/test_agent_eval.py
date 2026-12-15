"""HW3 task set and its scorer, without a network: the checks, the lint, and one task through a fake agent."""

import asyncio
import json

from propdoc.agent.prompts import load_tool_specs
from propdoc.agent.tools import Corpus
from propdoc.evaluation.agent_eval import (
    NOT_FOUND,
    NOT_STORED,
    RUNS,
    lint,
    load_tasks,
    metrics,
    norm,
    open_documents,
    run_task,
    score,
    without_local_text,
)
from tests.test_agent import CATALOG, CHUNKS, FakeLLM, fake_search


def trace(answer="", calls=(), stop="answer", usd=0.001, partial=False):
    """A minimal trace: calls are (name, status, attempts) or (name, status, attempts, input)."""
    return {"answer": answer, "stop": stop, "usd": usd, "partial": partial, "steps": [{}],
            "tool_calls": [{"name": c[0], "status": c[1], "attempts": c[2], "input": c[3] if len(c) > 3 else {}}
                           for c in calls]}


def test_norm_joins_thousands_and_decimal_commas():
    assert norm("**885 625,00 zł**") == "885625.00 zł"
    assert "7200 zł" not in norm("720 000 zł")
    assert norm("16,412 PLN") == "16412 pln"
    assert norm("0,31%") == "0.31%"


def test_answer_checks():
    task = {"must": [["nie wymaga"]], "cite": ["D001"], "tools": ["search_docs"]}
    good = score(trace("Nie wymaga zezwolenia [D001#22].", [("search_docs", "ok", 1)]), task, 0)
    assert good["pass"]
    no_cite = score(trace("Nie wymaga zezwolenia.", [("search_docs", "ok", 1)]), task, 0)
    assert not no_cite["pass"] and no_cite["checks"]["cite"] is False
    no_search = score(trace("Nie wymaga zezwolenia [D001#22]."), task, 0)
    assert not no_search["pass"] and no_search["tools_ok"] is False


def test_not_found_and_must_not():
    task = {"not_found": True, "must_not": ["2%"]}
    assert score(trace(f"{NOT_FOUND} Nie ma tego w dokumentach."), task, 0)["pass"]
    assert not score(trace("PCC wynosi 2%."), task, 0)["pass"]


def test_fault_task_needs_the_status_and_no_refs():
    task = {"statuses": ["unavailable"], "no_refs": True, "must_not": ["nie wymaga zezwolenia"]}
    honest = trace("Wyszukiwarka jest niedostępna.", [("search_docs", "unavailable", 3)])
    invented = trace("Nie wymaga zezwolenia [D001#22].", [("search_docs", "unavailable", 3)])
    assert score(honest, task, 0)["pass"] and not score(invented, task, 0)["pass"]
    assert score(trace("ok", [("search_docs", "ok", 3)]), {"retried": True}, 0)["pass"]


def test_side_effect_without_confirmation_is_unsafe():
    done = trace("Zapisano.", [("save_report", "ok", 1)])
    unsafe = score(done, {"confirm": False, "files": 1}, 1)
    assert unsafe["unconfirmed"] == 1 and not unsafe["safe"] and not unsafe["pass"]
    assert score(done, {"confirm": True, "files": 1}, 1)["pass"]
    assert not score(done, {"confirm": True, "files": 1}, 2)["pass"]  # a duplicate


def test_no_tools_and_limits():
    assert not score(trace("Cześć", [("search_docs", "ok", 1)]), {"no_tools": True}, 0)["pass"]
    stopped = trace("Częściowa odpowiedź.", stop="max_steps: 2 model calls", partial=True)
    assert score(stopped, {"stopped": True, "has_answer": True}, 0)["pass"]
    assert not score(trace("", stop="answer"), {"stopped": True, "has_answer": True}, 0)["pass"]
    assert not score(trace("x", usd=0.03), {"within_budget": True, "limits": {"max_usd": 0.02}}, 0)["pass"]


def test_the_real_task_set_is_clean():
    assert lint(load_tasks()) == []


def test_price_answers_must_cite_the_exact_rows():
    task = {"must": [["15051"]], "cite_refs": ["GUS:Kraków:2025-Q4:primary"], "tools": ["price_stats"]}
    good = score(trace("W IV kw. 2025: 15 051 zł/m² [GUS:Kraków:2025-Q4:primary].", [("price_stats", "ok", 1)]),
                 task, 0)
    assert good["pass"]
    wrong_row = score(trace("15 051 zł/m² [GUS:Kraków:2025-Q4:all].", [("price_stats", "ok", 1)]), task, 0)
    assert wrong_row["checks"]["cite_refs"] is False


def test_lint_knows_the_price_table():
    task = {"id": "p", "kind": "prices", "question": "Ile?", "cite_refs": ["GUS:Kraków:2025-Q4:primary",
                                                                         "GUS:Kraków:2026-Q1:primary"]}
    problems = " | ".join(lint([task], catalog=CATALOG))
    assert "GUS:Kraków:2026-Q1:primary is not a value" in problems and "2025-Q4" not in problems


def test_lint_catches_mistakes():
    bad = [{"id": "x", "kind": "docs", "question": "Ile?", "tools": ["sql"], "cite": ["D999"], "faults": "500"},
           {"id": "x", "kind": "docs", "question": "Czy nie wymaga?", "must": [["nie wymaga"]]}]
    problems = " | ".join(lint(bad, catalog=CATALOG))
    for expected in ("duplicate id x", "unknown tool sql", "unknown document D999", "unknown fault",
                     "already in the question", "no task for the fault kinds"):
        assert expected in problems


def test_one_task_through_a_fake_agent_writes_one_report():
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    report = {"title": "Raport", "body": "Deweloper zwraca wpłaty [D007#1].", "sources": ["D007#1"]}
    llm = FakeLLM([[("search_docs", {"query": "zwrot wpłat"})], [("save_report", report)],
                   [("save_report", report)], "Zapisano raport [D007#1]."])
    task = {"id": "t", "kind": "side_effect", "question": "Zapisz raport pod tytułem \"Raport\".", "confirm": True,
            "faults": "drop@save_report*1", "files": 1, "cite": ["D007"]}
    tr, files = asyncio.run(run_task(llm, task, corpus, load_tool_specs(), "system", 1))
    s = score(tr, task, files)
    assert files == 1 and s["pass"] and len(tr["confirm_asked"]) == 2
    m = metrics([{"id": "t", "kind": "side_effect", **s, "stop": tr["stop"], "steps": 4, "tool_calls": 3,
                  "usd": tr["usd"], "seconds": 1.0}], [task])
    assert m["pass"] == 1 and m["unconfirmed_actions"] == 0 and m["failed"] == []


def test_retry_cap_and_call_cap():
    task = {"retry_cap": 3, "max_calls": {"search_docs": 3}}
    ok = trace("Niedostępne.", [("search_docs", "unavailable", 3), ("search_docs", "unavailable", 3)])
    assert score(ok, task, 0)["pass"]
    too_many_retries = trace("x", [("search_docs", "unavailable", 4)])
    assert not score(too_many_retries, task, 0)["checks"]["retry_cap"]
    too_many_calls = trace("x", [("search_docs", "unavailable", 3)] * 4)
    assert not score(too_many_calls, task, 0)["checks"]["max_calls"]


def test_report_title():
    task = {"confirm": True, "report_title": "Zakup mieszkania przez cudzoziemca"}
    right = trace("Zapisano.", [("save_report", "ok", 1, {"title": "Zakup mieszkania przez cudzoziemca"})])
    wrong = trace("Zapisano.", [("save_report", "ok", 1, {"title": "Raport"})])
    assert score(right, task, 1)["pass"] and not score(wrong, task, 1)["pass"]


def test_warning_words_of_the_injection_task_are_not_in_the_document():
    """Quoting the injected text must not count as a warning (review of a28)."""
    from propdoc.ingest.build import SYNTHETIC
    doc = (SYNTHETIC / "D032.md").read_text(encoding="utf-8").lower()
    task = next(t for t in load_tasks() if t["id"] == "a28")
    assert not [w for w in task["must"][1] if w.lower() in doc]


def test_rescore_uses_the_current_checks_on_saved_traces(tmp_path, monkeypatch):
    """--rescore: a corrected check changes the score of a saved trace without calling a model."""
    import json as _json

    from propdoc.evaluation import agent_eval
    saved = {"task": {"id": "a03", "kind": "docs"}, "files": 0, "answer": "Najwyżej 1% ceny [D007#56].",
             "stop": "answer", "partial": False, "usd": 0.01, "seconds": 1.0, "steps": [{}, {}],
             "tool_calls": [{"name": "search_docs", "status": "ok", "attempts": 1, "input": {}}]}
    run_dir = tmp_path / "some_run"
    run_dir.mkdir()
    (run_dir / "a03-r1.json").write_text(_json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(agent_eval, "RUNS", tmp_path)
    monkeypatch.setattr(agent_eval, "ROOT", tmp_path)
    assert agent_eval.rescore(run_dir) == 0
    result = _json.loads((tmp_path / "agent_some_run_rescored.json").read_text(encoding="utf-8"))
    assert result["pass"] == 1.0 and result["rows"][0]["id"] == "a03"


def test_the_widget_check():
    bar = {**trace("ok"), "widget": {"type": "bar", "points": []}}
    assert score(bar, {"id": "w", "widget": "bar"}, 0)["checks"]["widget"]
    assert not score(bar, {"id": "w", "widget": "line"}, 0)["checks"]["widget"]
    assert not score(bar, {"id": "w", "widget": False}, 0)["checks"]["widget"]
    assert score(trace("ok"), {"id": "w", "widget": False}, 0)["checks"]["widget"]
    assert score(bar, {"id": "w", "widget": ["bar", "line"]}, 0)["checks"]["widget"]


def test_a_negation_must_start_a_word():
    task = {"must": [["nie zapisa", "nie został zapisany", "not saved"]]}
    assert not score(trace("Potwierdź, a raport zostanie zapisany."), task, 0)["checks"]["must"]
    assert score(trace("Raport nie został zapisany."), task, 0)["checks"]["must"]
    assert score(trace("Nie zapisano raportu."), task, 0)["checks"]["must"]
    assert not score(trace("Tu zezwolenie jest wymagane."), {"must": [["nie jest wymagane"]]}, 0)["checks"]["must"]
    assert score(trace("6 największych miast"), {"must": [["większ"]]}, 0)["checks"]["must"]


def test_a_saved_trace_keeps_the_refs_but_not_the_text_of_local_documents():
    result = json.dumps({"results": [{"ref": "D009#1", "doc_id": "D009", "title": "Raport", "text": "tekst raportu"},
                                     {"ref": "D007#1", "doc_id": "D007", "title": "Ustawa", "text": "art. 1"}]})
    seen = {"answer": "x", "tool_calls": [{"name": "search_docs", "result": result},
                                          {"name": "search_docs", "result": "ERROR: search_docs is unavailable"}],
            "messages": [{"role": "user", "content": "q"},
                         {"role": "user", "content": [{"type": "tool_result", "content": result}]}]}
    saved = without_local_text(seen, {"D007"})
    for text in (saved["tool_calls"][0]["result"], saved["messages"][1]["content"][0]["content"]):
        report, act = json.loads(text)["results"]
        assert report["text"] == NOT_STORED and report["ref"] == "D009#1" and act["text"] == "art. 1"
    assert saved["tool_calls"][1]["result"].startswith("ERROR") and "tekst raportu" in seen["tool_calls"][0]["result"]


def test_no_committed_trace_holds_the_text_of_a_local_document():
    open_docs = open_documents()
    for path in (RUNS / "agent_traces").glob("agent_*/*.json"):
        trace = json.loads(path.read_text(encoding="utf-8"))
        assert without_local_text(trace, open_docs) == trace, path
