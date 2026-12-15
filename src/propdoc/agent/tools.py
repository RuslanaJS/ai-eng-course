"""The agent's tools and the data shapes they accept and return.

What is here:
    search_docs    finds fragments of laws and NBP reports (uses the HW2 search)
    get_document   the catalogue record of one document: date, status, other versions
    calculate      exact arithmetic, so the model never computes in its head
    save_report    writes the answer to reports/ (a side effect: a person confirms it)
    remember       stores a fact the user told about themselves (memory.py keeps it in SQLite)
    price_stats    transaction prices per m2 and numbers of sales by city and quarter (HW4: prices/query.py)
    show_widget    a chart or table of price_stats rows next to the answer (widgets/spec.py); only its
                   argument model is registered here: agent_loop runs it, because it needs the trace

Who uses it:
    tool_runner.execute() calls the tool functions by name, after checking the arguments
    against ARGS and before checking the result against RESULTS.
    agent/prompts.py reads ARGS to build the JSON schemas the model sees.
    agent/cli.py builds the tools once per run with make_tools().

The descriptions the model reads ("when to call this tool") are not here: they are in
prompts/agent_tools_vN.json, versioned like prompts.
"""

import ast
import csv
import hashlib
import json
import operator
import re
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..ingest.fetch import ROOT
from ..prices.query import PriceArgs, PriceResult, price_stats
from ..widgets.spec import TOOL as WIDGET_TOOL
from ..widgets.spec import WidgetArgs

MANIFEST = ROOT / "data" / "manifest.csv"
REPORTS = ROOT / "reports"
TEXT_CHARS = 1800  # one chunk is at most about 500 tokens; this keeps a whole chunk
CLIENT_GROUPS = ("public",)  # the groups this agent's user belongs to; chunks carry an `access` list
CLOSED_LICENCES = ("restricted",)  # licence statuses whose texts may not be served to anyone


class AccessDenied(Exception):
    """Raised by a tool when the document exists but this client may not read it (HTTP 403)."""


class NotFound(Exception):
    """Raised by a tool when the document is not in the corpus (HTTP 404)."""


# ---------------------------------------------------------------- argument shapes
# A Pydantic model describes and validates data: tool_runner.execute() turns the model's JSON into
# one of these objects, or returns the validation error to the model. extra="forbid" rejects
# arguments the tool does not know.

class Args(BaseModel):
    """Base of all argument models: unknown arguments are an error, not silently ignored."""

    model_config = ConfigDict(extra="forbid")


class SearchArgs(Args):
    """Arguments of search_docs: the query, how many fragments, and two optional filters."""

    query: str = Field(min_length=2, max_length=300)
    k: int = Field(default=4, ge=1, le=8)
    include_superseded: bool = False
    doc_type: Literal["law", "report", "guide"] | None = None


class DocArgs(Args):
    """Arguments of get_document: one document id such as D007."""

    doc_id: str = Field(pattern=r"^D\d{3}$")


class CalcArgs(Args):
    """Arguments of calculate: one arithmetic expression."""

    expression: str = Field(min_length=1, max_length=200)


class ReportArgs(Args):
    """Arguments of save_report: a title the user gave, the text, and the refs it cites."""

    title: str = Field(min_length=3, max_length=80)
    body: str = Field(min_length=20, max_length=8000)
    sources: list[str] = Field(min_length=1, max_length=20)


FACT_KEYS = ("citizenship", "residence", "city", "preference")
ENUMS = {"citizenship": ("eu", "non_eu"),  # whether the EU-buyer rules or the permit rules apply
         "residence": ("none", "temporary", "permanent", "long_term_eu")}


class RememberArgs(Args):
    """Arguments of remember: one known key and a short value."""

    key: Literal["citizenship", "residence", "city", "preference"]
    value: str = Field(min_length=1, max_length=80)


# ---------------------------------------------------------------- result shapes
# Every tool result is checked against one of these. If a service changes its format (a field is
# renamed or missing), the check fails and the error is visible in the trace instead of a silent None.

class Hit(BaseModel):
    """One search result: where it is from and its text."""

    ref: str
    doc_id: str
    title: str
    doc_type: str
    version: str
    status: str
    effective: str
    where: str
    text: str


class SearchResult(BaseModel):
    """What search_docs returns."""

    results: list[Hit]


class DocResult(BaseModel):
    """What get_document returns."""

    doc_id: str
    title: str
    publisher: str
    doc_type: str
    version: str
    effective: str
    status: str
    series: str
    url: str
    other_versions: list[dict]


class CalcResult(BaseModel):
    """What calculate returns."""

    expression: str
    result: float


class RememberResult(BaseModel):
    """What remember returns: a short confirmation such as "saved city=Kraków (was Warszawa)"."""

    status: str


class ReportResult(BaseModel):
    """What save_report returns: saved now, or already saved earlier in this conversation."""

    status: Literal["saved", "already_saved"]
    file: str


# ---------------------------------------------------------------- search_docs and get_document

def load_catalog(path=MANIFEST):
    """Read data/manifest.csv into {document id: row}. The catalogue lists every document,
    also those that are not indexed or not allowed (their licence)."""
    with open(path, encoding="utf-8") as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def readable(chunk, groups=CLIENT_GROUPS):
    """True if the chunk's access groups include one of the client's groups."""
    return bool(set(chunk.get("access", [])) & set(groups))


def hit(chunk):
    """Turn a chunk from the HW2 index into the short result the model reads."""
    page = f"p. {chunk['page_start']}" if chunk.get("page_start") else ""
    where = " | ".join(x for x in (chunk["section"], chunk["label"], page) if x)
    return {"ref": chunk["chunk_id"], "doc_id": chunk["doc_id"], "title": chunk["title"],
            "doc_type": chunk.get("doc_type", ""), "version": chunk["version"], "status": chunk["status"], "effective": chunk["effective"] or "",
            "where": where, "text": chunk["text"][:TEXT_CHARS]}


DEGRADED_KEY = "degraded"  # why a search ran without vectors (retrieval/search.py), for the trace only
STAGES_KEY = "stages_ms"  # the search stage timings in a search_docs result, for the trace only


class Corpus:
    """search_docs and get_document over the HW2 chunks, limited to what the client may read.

    Everything heavy is loaded on first use: the chunks (data/processed/chunks*.jsonl), and the
    search with its index and reranker (retrieval/search.py). Tests pass a fake search and a few
    chunks instead, so they need no network and no model."""

    def __init__(self, search=None, chunks=None, catalog=None, groups=CLIENT_GROUPS):
        """search: function(query, filters) -> chunks; chunks: list of chunk dicts; catalog: from
        load_catalog(); groups: the client's access groups. Missing ones are loaded later."""
        self._search, self._chunks, self.groups = search, chunks, groups
        self.catalog = catalog if catalog is not None else load_catalog()

    @property
    def chunks(self):
        """All chunks of the corpus, loaded from disk the first time they are needed."""
        if self._chunks is None:
            from ..retrieval.store import load_chunks
            self._chunks = load_chunks()
        return self._chunks

    @property
    def search(self):
        """The best HW2 search (hybrid + rerank, Gemini vectors), built the first time it is needed.
        Building it loads the index and the reranker, which takes several seconds. If Gemini does not answer
        for a query, the search goes on without vectors."""
        if self._search is None:
            from ..answering.answer import CONFIG
            from ..retrieval.embed import EmbedderDown
            from ..retrieval.search import make_configs
            from .faults import Faults  # faults.py imports this module
            faults = Faults.from_env()

            def check():
                """Break the query embedding if FAULTS names it (503@embed)."""
                if kind := faults.take_named("embed"):
                    raise EmbedderDown(f"{kind} (injected)")

            self._search = make_configs(self.chunks, [CONFIG.split("[")[1].rstrip("]")], fallback=True,
                                        check=check)[CONFIG]
        return self._search

    def search_docs(self, args: SearchArgs) -> dict:
        """The search_docs tool: versions in force by default, older ones on request, only chunks
        the client may read, at most k results. STAGES_KEY holds the time of each search stage in ms,
        DEGRADED_KEY the reason if the search had no vectors; tool_runner moves both into the trace, so the
        model never reads them."""
        filters = {} if args.include_superseded else {"status": ["current", "upcoming"]}
        if args.doc_type:
            filters["doc_type"] = [args.doc_type]
        from ..retrieval.search import DEGRADED, stages
        with stages() as ms:
            found = [c for c in self.search(args.query, filters or None) if readable(c, self.groups)]
        degraded = ms.pop(DEGRADED, None)
        return {"results": [hit(c) for c in found[:args.k]], STAGES_KEY: ms,
                **({DEGRADED_KEY: degraded} if degraded else {})}

    def get_document(self, args: DocArgs) -> dict:
        """The get_document tool: the catalogue record and the other versions of the same series.
        Raises NotFound (not in the catalogue or not indexed) or AccessDenied (licence or group)."""
        row = self.catalog.get(args.doc_id)
        if row is None:
            raise NotFound(f"{args.doc_id} is not in the corpus catalogue")
        if row["license_status"] in CLOSED_LICENCES:
            raise AccessDenied(f"{args.doc_id} ({row['publisher']}): its licence does not allow serving it")
        mine = [c for c in self.chunks if c["doc_id"] == args.doc_id]
        if not mine:
            raise NotFound(f"{args.doc_id} is listed in the catalogue but not indexed, so its text is not available")
        if not any(readable(c, self.groups) for c in mine):
            raise AccessDenied(f"{args.doc_id} belongs to a group this client is not in")
        series = row["series"]
        others = [{"doc_id": r["id"], "version": r["period_or_version"], "effective": r["effective"]}
                  for r in self.catalog.values() if r["series"] == series and r["id"] != args.doc_id]
        return {"doc_id": args.doc_id, "title": row["title"], "publisher": row["publisher"],
                "doc_type": row["doc_type"], "version": row["period_or_version"], "effective": row["effective"],
                "status": mine[0]["status"], "series": series, "url": row["url"], "other_versions": others}


# ---------------------------------------------------------------- calculate

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"min": min, "max": max, "round": round, "abs": abs}


def _eval(node):
    """Compute one node of the parsed expression. Only numbers, + - * /, signs and
    min/max/round/abs are allowed; anything else (names, attributes, imports) raises ValueError."""
    if isinstance(node, ast.Expression):
        return _eval(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS \
            and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError(f"not allowed in an expression: {ast.unparse(node)!r}")


def calculate(args: CalcArgs) -> dict:
    """The calculate tool. The expression is parsed into a syntax tree and computed by _eval;
    it is never run as code."""
    return {"expression": args.expression, "result": round(_eval(ast.parse(args.expression, mode="eval")), 6)}


# ---------------------------------------------------------------- save_report (a side effect)

def slug(text):
    """A safe file name part from a title: lower case latin letters, digits and dashes."""
    text = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return text[:60] or "report"


class Reports:
    """The save_report tool and its idempotency index (reports/index.json).

    The idempotency key is the conversation id plus the title. A call retried after an error or a
    dropped connection finds its key in the index and returns the file written before, so there
    is never a duplicate. The confirmation by a person is not here: tool_runner's guard asks before
    this code runs."""

    def __init__(self, folder=REPORTS, conversation="cli"):
        """folder: where reports go (tests use a temporary folder); conversation: the id that scopes
        the idempotency key."""
        self.folder, self.conversation = Path(folder), conversation

    def key(self, title):
        """The idempotency key: a hash of the conversation and the title (case and spaces ignored)."""
        return hashlib.sha256(f"{self.conversation}\n{' '.join(title.lower().split())}".encode()).hexdigest()[:16]

    def save_report(self, args: ReportArgs) -> dict:
        """Write reports/<date>-<title>-<key>.md, or return the file already written for this key."""
        self.folder.mkdir(parents=True, exist_ok=True)
        index_path = self.folder / "index.json"
        index = json.loads(index_path.read_text(encoding="utf-8")) if index_path.exists() else {}
        key = self.key(args.title)
        if key in index:
            return {"status": "already_saved", "file": index[key]}
        name = f"{date.today().isoformat()}-{slug(args.title)}-{key[:6]}.md"
        sources = "\n".join(f"- {s}" for s in args.sources)
        text = f"# {args.title}\n\n{args.body.strip()}\n\n## Sources\n\n{sources}\n"
        (self.folder / name).write_text(text, encoding="utf-8")
        index[key] = name
        index_path.write_text(json.dumps(index, indent=1), encoding="utf-8")
        return {"status": "saved", "file": name}


# ---------------------------------------------------------------- the registry

ARGS = {"search_docs": SearchArgs, "get_document": DocArgs, "calculate": CalcArgs, "save_report": ReportArgs,
        "remember": RememberArgs, "price_stats": PriceArgs, WIDGET_TOOL: WidgetArgs}
RESULTS = {"search_docs": SearchResult, "get_document": DocResult, "calculate": CalcResult,
           "save_report": ReportResult, "remember": RememberResult, "price_stats": PriceResult}
SIDE_EFFECTS = {"save_report"}  # change something outside the conversation: confirmation in code, no retries
USER_SUPPLIED = {"save_report": ["title"]}  # arguments the user must have said; the model may not invent them


def make_tools(corpus=None, reports=None, memory=None, user="cli", prices=None):
    """The table {tool name: function} that tool_runner.execute() calls by name.

    Pass corpus and reports to control them (tests pass fakes and a temporary folder);
    without them the real corpus and the reports/ folder are used. remember is there only when a
    memory.MemoryStore is given; it writes the facts of `user`. prices: a prices.query.PriceTable (tests
    pass a small one); by default the committed table, loaded on the first call."""
    corpus = corpus or Corpus()
    reports = reports or Reports()
    tools = {"search_docs": corpus.search_docs, "get_document": corpus.get_document,
             "calculate": calculate, "save_report": reports.save_report,
             "price_stats": prices.price_stats if prices is not None else price_stats,
             WIDGET_TOOL: None}  # listed so that its spec is offered; agent_loop runs it, never tool_runner
    if memory is not None:
        tools["remember"] = lambda args: {"status": memory.remember(user, args.key, args.value)}
    return tools
