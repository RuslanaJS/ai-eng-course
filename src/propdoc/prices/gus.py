"""Transaction prices of flats from GUS (Statistics Poland), Bank Danych Lokalnych (BDL), over its REST API.

What we take (subject K48 "Rynek nieruchomości", group G597 "Rynkowa sprzedaż lokali mieszkalnych"), quarterly,
for the six largest cities (BDL level 5, "powiat m. ..."), for the whole market, the primary market (new flats
from developers) and the secondary market, all flat sizes together:
    P3793   median price of 1 m2 of flats sold in market transactions   (PLN)
    P3794   mean price of 1 m2 of flats sold in market transactions     (PLN)
    P3789   number of flats sold in market transactions                  (count)
The prices come from notarial deeds registered by the state, so they are real sale prices, published with a
delay: in December 2026 the latest quarter is 2025 Q4.

Every BDL value carries an attribute: "1" is an ordinary value, "50" means "not available yet" (sent as 0),
"4" or "91" mean "no information or statistical secrecy" (also 0). Only attributes that the BDL calls a value
("wartość") are kept; the others become an empty value with their symbol in `note`, never a 0.

Licence: CC BY 4.0, attribution "Źródło: GUS" (https://api.stat.gov.pl/Home/BdlApi). Limits: 1000 requests in
12 h without a key, 5000 with a free key sent as the X-ClientId header (GUS_BDL_KEY in .env). Every answer is
kept in data/raw/prices/gus/ (gitignored), so a rebuild asks the API again only with --refresh.

Who uses it: prices/build.py (`make prices`). Tests pass a fake `get` function instead of the network.
"""

import json
import os
import re
import time
from pathlib import Path

import httpx

from ..ingest.fetch import ROOT

API = "https://bdl.stat.gov.pl/api/v1"
RAW = ROOT / "data" / "raw" / "prices" / "gus"
CITIES = {  # BDL unit ids of the cities with powiat rights (not the rural powiats around them)
    "Warszawa": "071412865000",
    "Kraków": "011212161000",
    "Wrocław": "030210564000",
    "Poznań": "023016264000",
    "Gdańsk": "042214361000",
    "Łódź": "051011661000",
}
SUBJECTS = {"P3793": "median_price_m2", "P3794": "mean_price_m2", "P3789": "deals"}
MARKETS = {"ogółem": "all", "rynek pierwotny": "primary", "rynek wtórny": "secondary"}
VALUE_ATTRIBUTES = {1, 3, 9, 11, 13, 20, 21, 97}  # BDL attributes whose value is a real number
NOTES = {50: "not available yet", 4: "no information or statistical secrecy", 91: "no information or statistical secrecy"}
PAUSE = 0.3  # seconds between API calls, below the 5 per second of the anonymous limit


def http_get(path, params):
    """One GET to the BDL API, with the key from GUS_BDL_KEY if there is one; returns the JSON.
    params: a dict, or a list of (name, value) pairs when a name repeats (var-id)."""
    key = os.getenv("GUS_BDL_KEY", "").strip()
    pairs = list(params.items()) if isinstance(params, dict) else list(params)
    response = httpx.get(f"{API}/{path}", params=[*pairs, ("format", "json")],
                         headers={"X-ClientId": key} if key else {}, timeout=30)
    response.raise_for_status()
    body = response.json()
    if "errorResult" in body:
        raise RuntimeError(f"BDL API: {body['errorResult']}")
    time.sleep(PAUSE)
    return body


def cached(name, fetch, refresh=False, folder=RAW):
    """The JSON kept in folder/<name>.json, or fetch() it and keep it."""
    path = Path(folder) / f"{name}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    body = fetch()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, ensure_ascii=False, indent=1), encoding="utf-8")
    return body


def all_pages(get, path, params, page_size=100):
    """Every page of a BDL list (the API sends at most page-size items and a links.next to the rest), joined
    into one body with all the results."""
    pairs = list(params.items()) if isinstance(params, dict) else list(params)
    results, page = [], 0
    while True:
        body = get(path, [*pairs, ("page-size", page_size), ("page", page)])
        results += body.get("results", [])
        if not body.get("links", {}).get("next") or not body.get("results"):
            return {**body, "results": results}
        page += 1


def variables(subject, get=http_get, refresh=False, folder=RAW):
    """{variable id: (subject, quarter 1-4, market)} of one subject, for all flat sizes together.
    BDL names a variable "1 kwartał / rynek pierwotny / ogółem": quarter, market, size group."""
    body = cached(f"variables-{subject}", lambda: all_pages(get, "variables", {"subject-id": subject}),
                  refresh, folder)
    found = {}
    for v in body["results"]:
        quarter = re.match(r"(\d) kwartał", v.get("n1", ""))
        if quarter and v.get("n2") in MARKETS and v.get("n3") == "ogółem":
            found[v["id"]] = (subject, int(quarter.group(1)), MARKETS[v["n2"]])
    return found


def city_values(unit, variable_ids, get=http_get, refresh=False, folder=RAW):
    """The values of the given variables for one unit: [(variable id, year, value or None, note)]."""
    params = [("var-id", v) for v in sorted(variable_ids)]

    def fetch():
        return all_pages(get, f"data/by-unit/{unit}", params)

    body = cached(f"data-{unit}", fetch, refresh, folder)
    rows = []
    for series in body["results"]:
        for point in series["values"]:
            attr = point.get("attrId", 1)
            value = point["val"] if attr in VALUE_ATTRIBUTES else None
            rows.append((series["id"], int(point["year"]), value, NOTES.get(attr, "" if value is not None else
                                                                             f"BDL attribute {attr}")))
    return rows


def transactions(get=http_get, refresh=False, folder=RAW):
    """All rows of the transactions table: one per city, quarter and market, with the three measures and
    the BDL variable ids each one came from."""
    var_map = {}
    for subject in SUBJECTS:
        var_map.update(variables(subject, get, refresh, folder))
    table = {}
    for city, unit in CITIES.items():
        for var_id, year, value, note in city_values(unit, var_map, get, refresh, folder):
            subject, quarter, market = var_map[var_id]
            row = table.setdefault((city, year, quarter, market), {
                "city": city, "year": year, "q": quarter, "quarter": f"{year}-Q{quarter}", "market": market,
                "median_price_m2": None, "mean_price_m2": None, "deals": None, "notes": [], "variables": []})
            row[SUBJECTS[subject]] = value
            row["variables"].append(f"{subject}:{var_id}")
            if note:
                row["notes"].append(f"{SUBJECTS[subject]}: {note}")
    rows = [table[k] for k in sorted(table)]
    check(rows)
    return rows


def check(rows):
    """Stop the build if a city has no price at all or a measure is missing everywhere: the API changed or an
    answer was cut, and a table of empty cells must not replace a good one."""
    for city in sorted({r["city"] for r in rows}):
        if not any(r["median_price_m2"] is not None for r in rows if r["city"] == city):
            raise RuntimeError(f"GUS: no median price for {city}; check the API answers in {RAW}")
    for measure in SUBJECTS.values():
        if not any(r[measure] is not None for r in rows):
            raise RuntimeError(f"GUS: no value of {measure} at all")
