"""The widget spec: a small chart or table next to the agent's answer, where every number has its source.

    agent -> show_widget(type="bar", title="...", metric="median_price_m2",
                         refs=["GUS:Warszawa:2025-Q4:secondary", "GUS:Łódź:2025-Q4:secondary"])
    code  -> Widget(type, title, metric, unit, market, points=[Point(city, quarter, value, ref), ...], source, ...)

The model chooses what to show (the type, the title, which rows); it never writes a number. build() takes
every value from a price_stats result of the same request, found by its ref, so a widget cannot show a number
that no tool returned. A ref that no price_stats call of this request returned (for this metric) is an error
the model reads, and it can fetch the row first.

Types: bar (one quarter, several cities), line (several quarters; one line per city), table (anything).
The spec is plain JSON (Widget.model_dump()); the HTML page (api/static/index.html) draws it.

Who uses it: agent/agent_loop.py runs show_widget itself (it needs this request's price_stats results, which
only the trace has), puts the widget into trace["widget"] and streams it as a "widget" event; agent/tools.py
registers WidgetArgs so the model gets the tool's schema; api/schemas.py returns the widget with the answer.
"""

import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PRICE_REF = r"^GUS:[^:]+:20\d{2}-Q[1-4]:(all|primary|secondary)$"
MAX_POINTS = 60
TOOL = "show_widget"


class WidgetArgs(BaseModel):
    """What the model sends: the type, a title, the measure, and the refs of the price_stats rows to show."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["bar", "line", "table"]
    title: str = Field(min_length=3, max_length=120)
    metric: Literal["median_price_m2", "mean_price_m2", "deals"] = "median_price_m2"
    refs: list[str] = Field(min_length=1, max_length=MAX_POINTS)

    @model_validator(mode="after")
    def refs_are_price_refs(self):
        """Every ref must look like a price table ref, and none may repeat."""
        bad = [r for r in self.refs if not re.match(PRICE_REF, r)]
        if bad:
            raise ValueError(f"not a price ref: {bad[0]!r} (expected GUS:<city>:<quarter>:<market>)")
        if len(set(self.refs)) != len(self.refs):
            raise ValueError("a ref is listed twice")
        return self


class Point(BaseModel):
    """One number of the widget and the price table row it comes from."""

    city: str
    quarter: str
    value: float
    ref: str


class Widget(BaseModel):
    """The spec the API returns and the page draws."""

    type: Literal["bar", "line", "table"]
    title: str
    metric: str
    unit: str
    market: str = Field(description="all, primary or secondary; 'mixed' if the points come from several")
    points: list[Point] = Field(min_length=1, max_length=MAX_POINTS)
    source: str
    attribution: str
    latest_quarter_in_source: str

    @model_validator(mode="after")
    def shape_fits_type(self):
        """bar: one quarter (cities side by side); line: at least two quarters (a change over time)."""
        quarters = {p.quarter for p in self.points}
        if self.type == "bar" and len(quarters) > 1:
            raise ValueError("a bar widget shows one quarter; for several quarters use line or table")
        if self.type == "line" and len(quarters) < 2:
            raise ValueError("a line widget needs at least two quarters; for one quarter use bar or table")
        return self


def price_rows(tool_calls):
    """{(metric, ref): (row, result)} from the successful price_stats calls of one request. A later call
    for the same row replaces an earlier one (the value is the same: the table does not change in a request)."""
    rows = {}
    for call in tool_calls:
        if call["name"] != "price_stats" or call["status"] != "ok":
            continue
        result = json.loads(call["result"])
        for row in result["rows"]:
            rows[(result["metric"], row["ref"])] = (row, result)
    return rows


def build(args: WidgetArgs, tool_calls) -> Widget:
    """The widget from the model's arguments and the price_stats results in `tool_calls` (trace records).
    Raises ValueError if a ref is not in those results or the type does not fit the points."""
    rows = price_rows(tool_calls)
    unknown = [r for r in args.refs if (args.metric, r) not in rows]
    if unknown:
        raise ValueError(f"no price_stats result of this request has {args.metric} for {', '.join(unknown)}: "
                         "call price_stats for these rows first, or show only refs it returned")
    picked = [rows[(args.metric, r)] for r in args.refs]
    points = sorted((Point(**row) for row, _ in picked), key=lambda p: (p.quarter, p.city))
    first = picked[0][1]
    markets = {result["market"] for _, result in picked}
    return Widget(type=args.type, title=args.title, metric=args.metric, unit=first["unit"],
                  market=markets.pop() if len(markets) == 1 else "mixed", points=points, source=first["source"],
                  attribution=first["attribution"], latest_quarter_in_source=first["latest_quarter_in_source"])
