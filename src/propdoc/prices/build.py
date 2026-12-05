"""Build the price table: `make prices` (uv run python -m propdoc.prices.build [--refresh]).

    prices/gus.py     GUS BDL API -> transaction prices per m2, by city, quarter and market
    prices/build.py   writes them to data/prices/transactions.csv and the provenance to data/prices/sources.json
    prices/query.py   loads the CSV into DuckDB (in memory) and answers price_stats() with parameterised SQL

The table is a CSV in the repository, not a DuckDB file: it is small (about 1200 rows), its changes are
readable in a diff, and CI and a fresh clone have it without any download. DuckDB reads it at start-up.
The raw API answers stay in data/raw/prices/ (gitignored); --refresh asks the API again.

Who uses it: `make prices`. The data is open (GUS: CC BY 4.0), so the CSV is committed.
"""

import argparse
import csv
import hashlib
import json
import time

from dotenv import load_dotenv

from ..ingest.fetch import ROOT
from . import gus

OUT = ROOT / "data" / "prices"
COLUMNS = ["city", "quarter", "year", "q", "market", "median_price_m2", "mean_price_m2", "deals", "source",
           "variables", "notes"]
SOURCES = {
    "gus_bdl": {
        "name": "GUS, Bank Danych Lokalnych: rynkowa sprzedaż lokali mieszkalnych (dane kwartalne)",
        "publisher": "Główny Urząd Statystyczny (Statistics Poland)",
        "url": "https://bdl.stat.gov.pl/bdl/dane/podgrup/temat/K48",
        "api": gus.API,
        "licence": "CC BY 4.0",
        "attribution": "Źródło: GUS, Bank Danych Lokalnych",
        "what": "transaction prices of flats from notarial deeds: median and mean PLN per m2, number of sales",
        "subjects": {"P3793": "median price of 1 m2", "P3794": "mean price of 1 m2", "P3789": "number of flats sold"},
    },
}


def write_transactions(rows, out=OUT):
    """Write the GUS rows to out/transactions.csv; returns the file's sha256."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / "transactions.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({**{k: r.get(k) for k in COLUMNS}, "source": "gus_bdl",
                             "variables": " ".join(r["variables"]), "notes": "; ".join(r["notes"])})
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    """Fetch (or read from the cache) the GUS data, write the table and its provenance, print a summary."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--refresh", action="store_true", help="ask the API again instead of the cached answers")
    args = parser.parse_args(argv)
    load_dotenv()
    rows = gus.transactions(refresh=args.refresh)
    digest = write_transactions(rows)
    quarters = sorted({r["quarter"] for r in rows if r["median_price_m2"] is not None})
    provenance = {"gus_bdl": {**SOURCES["gus_bdl"], "cities": gus.CITIES, "rows": len(rows),
                              "first_quarter": quarters[0], "last_quarter": quarters[-1],
                              "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                              "file": "data/prices/transactions.csv", "sha256": digest}}
    (OUT / "sources.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    missing = sum(1 for r in rows if r["median_price_m2"] is None)
    print(f"transactions: {len(rows)} rows, {len(gus.CITIES)} cities, {quarters[0]} .. {quarters[-1]}, "
          f"{missing} without a median price")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
