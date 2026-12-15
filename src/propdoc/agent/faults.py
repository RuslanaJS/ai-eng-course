"""Fault injection: make tools fail on purpose, to test how the agent behaves when a service breaks.

Set the environment variable FAULTS before a run, for example:
    FAULTS=503@search_docs*2      the first two search_docs calls answer HTTP 503, then it works
    FAULTS=timeout                every tool call times out
    FAULTS=schema@get_document    get_document returns data with renamed fields
    FAULTS=403                    every tool answers "access denied"
    FAULTS=drop@save_report*1     the first save_report runs, but its answer is lost on the way back
Kinds: timeout, 429, 503, schema, 403, drop. "@tool" limits a fault to one tool, "*n" to its first n calls.
Several faults are separated by commas.

Three names are not tools and have to be named, a fault for "every tool" does not touch them:
    FAULTS=503@llm                the main model fails, the backup answers (fallback.py)
    FAULTS=503@llm,503@llm-backup both models fail: the API answers 503
    FAULTS=503@embed              the embedding of the query fails, the search uses the words only (tools.Corpus)
They take timeout, 429 and 503.

Who uses it: tool_runner.execute() asks Faults.take() before and after each tool call;
fallback.FallbackLLM and tools.Corpus ask Faults.take_named(). agent/cli.py reads FAULTS from the environment
with Faults.from_env(). Tests build Faults.parse(...).
"""

import os
from dataclasses import dataclass, field

from .tools import AccessDenied

KINDS = ("timeout", "429", "503", "schema", "403", "drop")
SERVICES = ("llm", "llm-backup", "embed")  # not tools: the two models and the query embedding
STAGES = {"before": ("timeout", "429", "503", "403"), "after": ("schema",), "drop": ("drop",)}


class Unavailable(Exception):
    """A temporary failure of the service behind a tool (429, 503): a read-only call may be retried."""

    def __init__(self, code, message):
        """code: the HTTP status as text, e.g. "503"."""
        super().__init__(message)
        self.code = code


@dataclass
class Fault:
    """One fault from the FAULTS string: its kind, the tool it applies to, and how many calls."""

    kind: str
    tool: str | None = None  # None = every tool
    times: int | None = None  # None = every call
    used: int = 0  # how many calls it has broken so far

    def applies(self, name):
        """True if this fault should break the next call of tool `name`."""
        return (self.tool in (None, name)) and (self.times is None or self.used < self.times)


@dataclass
class Faults:
    """All faults of one run. Without FAULTS the list is empty and nothing is broken."""

    faults: list[Fault] = field(default_factory=list)

    @classmethod
    def parse(cls, spec):
        """Build Faults from a string like "503@search_docs*2,schema". Raises ValueError on an unknown kind."""
        faults = []
        for part in filter(None, (p.strip() for p in (spec or "").split(","))):
            kind, _, rest = part.partition("@")
            tool, _, times = rest.partition("*")
            if "*" in kind:
                kind, _, times = kind.partition("*")
            if kind not in KINDS:
                raise ValueError(f"unknown fault {kind!r}, expected one of {KINDS}")
            if tool in SERVICES and kind not in ("timeout", "429", "503"):
                raise ValueError(f"fault {kind!r} does not apply to {tool}, use timeout, 429 or 503")
            faults.append(Fault(kind, tool or None, int(times) if times else None))
        return cls(faults)

    @classmethod
    def from_env(cls):
        """Build Faults from the FAULTS environment variable (empty if it is not set)."""
        return cls.parse(os.getenv("FAULTS", ""))

    def take(self, name, stage):
        """The fault kind to inject into this call of tool `name`, or None, and count it as used.
        stage "before": timeout, 429, 503, 403 (the call fails); "after": schema (the result is broken);
        "drop": the call ran, but its answer is lost (a dropped connection)."""
        for f in self.faults:
            if f.kind in STAGES[stage] and f.applies(name):
                f.used += 1
                return f.kind
        return None

    def take_named(self, name):
        """The fault kind for the next call of a service that is not a tool (SERVICES), or None."""
        for f in self.faults:
            if f.tool == name and f.applies(name):
                f.used += 1
                return f.kind
        return None


def inject_before(kind, timeout):
    """Raise the exception a broken service would cause, as if the call had really failed."""
    if kind == "timeout":
        raise TimeoutError(f"no result after {timeout} s (injected)")
    if kind in ("429", "503"):
        raise Unavailable(kind, f"HTTP {kind} (injected)")
    if kind == "403":
        raise AccessDenied("HTTP 403 (injected)")


def break_format(result):
    """Imitate an API that changed its format: 'text' in search results becomes 'content', and the
    fields of any other result get a 'data_' prefix. The result check must then fail."""
    if "results" in result:
        return {"results": [{("content" if k == "text" else k): v for k, v in r.items()} for r in result["results"]]}
    return {f"data_{k}": v for k, v in result.items()}
