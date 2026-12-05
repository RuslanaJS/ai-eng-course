"""Read-only questions to the price table: what the price_stats tool will answer (HW4 step 1a).

    table = PriceTable()                                  # loads data/prices/transactions.csv into DuckDB
    table.price_stats(PriceArgs(cities=["Warszawa", "Kraków"], market="primary"))

No SQL ever comes from outside: PriceArgs allows only known cities, measures, markets and quarters of the
form 2025-Q4; the measure picks a column from a fixed table, everything else goes into the query as a
parameter (?), and a result has at most MAX_ROWS rows. The table is loaded into an in-memory DuckDB once.

Every row of a result says where it came from (source, the GUS variables) and the result says the latest
quarter the source has, so the agent does not present 2025 prices as today's. A quarter without a value is
listed in `missing` with the reason GUS gives ("not available yet"), never as 0.

Who uses it: agent/tools.py (the price_stats tool: PriceArgs, PriceResult, PriceTable) and the MCP server,
which serves the tool; tests use a small CSV.
"""

import functools
from typing import Literal

import duckdb
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..ingest.fetch import ROOT
from .build import SOURCES
from .gus import CITIES

TABLE = ROOT / "data" / "prices" / "transactions.csv"
MAX_ROWS = 200
DEFAULT_QUARTERS = 4  # without a period: the latest four quarters
COLUMNS = {"median_price_m2": "median_price_m2", "mean_price_m2": "mean_price_m2", "deals": "deals"}
UNITS = {"median_price_m2": "PLN per m2", "mean_price_m2": "PLN per m2", "deals": "flats sold"}
City = Literal[tuple(CITIES)]
QUARTER = r"^20\d{2}-Q[1-4]$"


class PriceArgs(BaseModel):
    """The arguments of price_stats: which cities, which measure, which market, which quarters."""

    model_config = ConfigDict(extra="forbid")
    cities: list[City] = Field(min_length=1, max_length=len(CITIES))
    metric: Literal["median_price_m2", "mean_price_m2", "deals"] = "median_price_m2"
    market: Literal["all", "primary", "secondary"] = "all"
    from_quarter: str | None = Field(default=None, pattern=QUARTER)
    to_quarter: str | None = Field(default=None, pattern=QUARTER)

    @model_validator(mode="after")
    def period_in_order(self):
        """from_quarter must not be after to_quarter."""
        if self.from_quarter and self.to_quarter and self.from_quarter > self.to_quarter:
            raise ValueError("from_quarter is after to_quarter")
        return self


class PriceRow(BaseModel):
    """One value of a price_stats result, with the ref to cite it by."""

    ref: str
    city: str
    quarter: str
    value: float


class MissingRow(BaseModel):
    """A quarter the source has no value for, and why."""

    ref: str
    city: str
    quarter: str
    reason: str


class PriceResult(BaseModel):
    """What price_stats returns; tool_runner checks every result against it."""

    source: str
    what: str
    licence: str
    attribution: str
    latest_quarter_in_source: str
    metric: str
    unit: str
    market: str
    period: list[str]
    rows: list[PriceRow]
    missing: list[MissingRow]


def previous_quarters(last, n):
    """The quarter n-1 quarters before `last` ("2025-Q4", 4 -> "2025-Q1")."""
    year, q = int(last[:4]), int(last[-1])
    index = year * 4 + (q - 1) - (n - 1)
    return f"{index // 4}-Q{index % 4 + 1}"


class PriceTable:
    """The transactions table in an in-memory DuckDB."""

    def __init__(self, path=TABLE):
        """Load the CSV written by `make prices`."""
        self.db = duckdb.connect(":memory:")
        self.db.execute("CREATE TABLE transactions AS SELECT * FROM read_csv(?, header = true, all_varchar = false)",
                        [str(path)])
        self.latest = self.db.execute(
            "SELECT max(quarter) FROM transactions WHERE median_price_m2 IS NOT NULL").fetchone()[0]

    def price_stats(self, args: PriceArgs) -> dict:
        """The asked measure per city and quarter, with its source; quarters without a value in `missing`."""
        to_q = args.to_quarter or self.latest
        from_q = args.from_quarter or previous_quarters(to_q, DEFAULT_QUARTERS)
        column = COLUMNS[args.metric]  # from a fixed table, never from the caller's text
        marks = ", ".join("?" for _ in args.cities)
        cursor = self.db.cursor()  # one cursor per call: tools run in worker threads, a DuckDB connection is not shared
        rows = cursor.execute(
            f"SELECT city, quarter, {column}, notes, variables FROM transactions "
            f"WHERE market = ? AND city IN ({marks}) AND quarter BETWEEN ? AND ? "
            f"ORDER BY quarter, city LIMIT ?",
            [args.market, *args.cities, from_q, to_q, MAX_ROWS + 1]).fetchall()
        cursor.close()
        if len(rows) > MAX_ROWS:
            raise ValueError(f"more than {MAX_ROWS} rows: ask for fewer cities or a shorter period")
        found, missing = [], []
        for city, quarter, value, notes, variables in rows:
            ref = f"GUS:{city}:{quarter}:{args.market}"
            if value is None:
                missing.append({"ref": ref, "city": city, "quarter": quarter, "reason": notes or "no value"})
            else:
                found.append({"ref": ref, "city": city, "quarter": quarter,
                              "value": int(value) if args.metric == "deals" else float(value)})
        source = SOURCES["gus_bdl"]
        return {"source": source["name"], "what": source["what"], "licence": source["licence"],
                "attribution": source["attribution"], "latest_quarter_in_source": self.latest,
                "metric": args.metric, "unit": UNITS[args.metric], "market": args.market,
                "period": [from_q, to_q], "rows": found, "missing": missing}


@functools.cache
def default_table():
    """The table of data/prices/, loaded once per process the first time a tool needs it."""
    return PriceTable()


def price_stats(args: PriceArgs) -> dict:
    """The price_stats tool over the committed table."""
    return default_table().price_stats(args)
