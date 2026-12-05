"""HW4 step 1a: the GUS price table without a network. A fake BDL API answers with the shapes the real one
returned on 2026-12-05 (variables named "1 kwartał / rynek pierwotny / ogółem", values with attributes)."""

import pytest
from pydantic import ValidationError

from propdoc.prices import gus
from propdoc.prices.build import write_transactions
from propdoc.prices.query import PriceArgs, PriceTable, previous_quarters

MARKETS = ["ogółem", "rynek pierwotny", "rynek wtórny"]


def fake_variables(subject):
    """Variables of a subject: 4 quarters x 3 markets x (all sizes, one size group to be ignored)."""
    base = {"P3793": 1000, "P3794": 2000, "P3789": 3000}[subject]
    results, n = [], 0
    for q in range(1, 5):
        for market in MARKETS:
            for size in ("ogółem", "do 40 m2"):
                n += 1
                results.append({"id": base + n, "n1": f"{q} kwartał", "n2": market, "n3": size})
    return {"results": results}


def paged(results, params):
    """Cut a list of results into pages as the BDL API does (page-size, page, links.next)."""
    args = {k: v for k, v in params if k in ("page", "page-size")}
    size, page = int(args.get("page-size", 10)), int(args.get("page", 0))
    chunk = results[page * size:(page + 1) * size]
    more = (page + 1) * size < len(results)
    return {"totalRecords": len(results), "results": chunk, "links": {"next": "..."} if more else {}}


def fake_get(path, params):
    """The BDL API in memory: Warszawa and Kraków have 2024 and 2025; prices grow by 100 a quarter; the number
    of sales of 2025 Q4 is "not available yet" (attribute 50, value 0). Answers come in pages."""
    params = list(params.items()) if isinstance(params, dict) else list(params)
    if path == "variables":
        return paged(fake_variables(dict(params)["subject-id"])["results"], params)
    ids = [int(v) for k, v in params if k == "var-id"]
    results = []
    for var_id in ids:
        subject = {1: "P3793", 2: "P3794", 3: "P3789"}[var_id // 1000]
        q = (var_id % 1000 - 1) // 6 + 1
        values = []
        for year in (2024, 2025):
            if subject == "P3789":
                attr = 50 if (year, q) == (2025, 4) else 1
                values.append({"year": str(year), "val": 0 if attr == 50 else 500, "attrId": attr})
            else:
                values.append({"year": str(year), "val": 10000 + (year - 2024) * 400 + q * 100, "attrId": 1})
        results.append({"id": var_id, "values": values})
    return paged(results, params)


def small_table(folder, monkeypatch):
    """A price table of Warszawa and Kraków, 2024-2025, built from the fake API; returns (rows, PriceTable).
    Other test files use it for the price_stats tool."""
    monkeypatch.setattr(gus, "CITIES", {"Warszawa": "071412865000", "Kraków": "011212161000"})
    rows = gus.transactions(get=fake_get, folder=folder / "raw")
    write_transactions(rows, folder)
    return rows, PriceTable(folder / "transactions.csv")


@pytest.fixture
def table(tmp_path, monkeypatch):
    return small_table(tmp_path, monkeypatch)


def test_only_the_all_sizes_variables_are_taken(tmp_path):
    found = gus.variables("P3793", get=fake_get, folder=tmp_path)
    assert len(found) == 12  # 4 quarters x 3 markets; "do 40 m2" is left out
    assert found[1001] == ("P3793", 1, "all") and found[1003] == ("P3793", 1, "primary")


def test_one_row_per_city_quarter_and_market(table):
    rows, _ = table
    assert len(rows) == 2 * 8 * 3  # 2 cities x 8 quarters x 3 markets; the size groups are not mixed in
    first = rows[0]
    assert first["quarter"] == "2024-Q1" and set(first) >= {"median_price_m2", "mean_price_m2", "deals"}
    assert all(r["market"] in ("all", "primary", "secondary") for r in rows)


def test_a_value_not_available_yet_is_empty_not_zero(table):
    rows, _ = table
    q4 = next(r for r in rows if r["quarter"] == "2025-Q4" and r["market"] == "all")
    assert q4["deals"] is None and "not available yet" in q4["notes"][0]
    assert q4["median_price_m2"] == 10000 + 400 + 400


def test_the_raw_answers_are_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(gus, "CITIES", {"Warszawa": "071412865000"})
    calls = []

    def counting(path, params):
        calls.append(path)
        return fake_get(path, params)

    gus.transactions(get=counting, folder=tmp_path)
    first = len(calls)
    gus.transactions(get=counting, folder=tmp_path)
    assert first == 4 and len(calls) == first  # 3 variable lists + 1 data call (one page each), then nothing new


def test_every_page_is_read(tmp_path):
    """The first real build read only the first 10 of 36 series: the API sends pages of 10 by default."""
    body = gus.all_pages(fake_get, "data/by-unit/071412865000", [("var-id", i) for i in range(1001, 1025)],
                         page_size=10)
    assert len(body["results"]) == 24


def test_a_city_without_prices_stops_the_build():
    rows = [{"city": "Warszawa", "median_price_m2": None, "mean_price_m2": None, "deals": 5}]
    with pytest.raises(RuntimeError, match="no median price for Warszawa"):
        gus.check(rows)


def test_price_stats_defaults_to_the_latest_four_quarters(table):
    _, prices = table
    result = prices.price_stats(PriceArgs(cities=["Warszawa"]))
    assert result["latest_quarter_in_source"] == "2025-Q4" and result["period"] == ["2025-Q1", "2025-Q4"]
    assert [r["quarter"] for r in result["rows"]] == ["2025-Q1", "2025-Q2", "2025-Q3", "2025-Q4"]
    assert result["rows"][0] == {"ref": "GUS:Warszawa:2025-Q1:all", "city": "Warszawa", "quarter": "2025-Q1",
                                 "value": 10500.0}
    assert result["licence"] == "CC BY 4.0" and result["unit"] == "PLN per m2"


def test_missing_values_are_listed_with_the_reason(table):
    _, prices = table
    result = prices.price_stats(PriceArgs(cities=["Kraków"], metric="deals", from_quarter="2025-Q3"))
    assert [r["quarter"] for r in result["rows"]] == ["2025-Q3"]
    assert result["missing"] == [{"ref": "GUS:Kraków:2025-Q4:all", "city": "Kraków", "quarter": "2025-Q4",
                                  "reason": "deals: not available yet"}]


def test_two_cities_and_a_market(table):
    _, prices = table
    result = prices.price_stats(PriceArgs(cities=["Warszawa", "Kraków"], market="primary",
                                          from_quarter="2024-Q4", to_quarter="2024-Q4"))
    assert [(r["city"], r["value"]) for r in result["rows"]] == [("Kraków", 10400.0), ("Warszawa", 10400.0)]
    assert result["market"] == "primary"


@pytest.mark.parametrize("bad", [
    {"cities": []}, {"cities": ["Lublin"]}, {"cities": ["Warszawa'; DROP TABLE transactions; --"]},
    {"cities": ["Warszawa"], "metric": "price; DELETE"}, {"cities": ["Warszawa"], "from_quarter": "2025-4"},
    {"cities": ["Warszawa"], "from_quarter": "2025-Q4", "to_quarter": "2025-Q1"},
    {"cities": ["Warszawa"], "sql": "SELECT 1"}])
def test_arguments_outside_the_white_list_are_refused(bad):
    with pytest.raises(ValidationError):
        PriceArgs(**bad)


def test_previous_quarters():
    assert previous_quarters("2025-Q4", 4) == "2025-Q1"
    assert previous_quarters("2025-Q2", 4) == "2024-Q3"
