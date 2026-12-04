"""The agent as an MCP client: the tools search_docs and get_document come from the PropDoc MCP server.

    with McpTools() as mcp:                 # starts mcp_server/server.py as a subprocess (stdio)
        specs = mcp.specs()                 # tools/list: names, descriptions, schemas from the server
        tools = {**make_tools(...), **mcp.functions()}
        ...                                 # the agent runs as before; these two tools now go over MCP

How it fits: tool_runner.execute() still validates the arguments, injects faults, retries and checks
the result format; only the last step, "call the tool", becomes an MCP request. The server's answers
map back to the same exceptions as the local tools: "403 Forbidden" -> AccessDenied, "404 Not Found"
-> NotFound, a timeout -> TimeoutError (retried by the runner), a lost connection -> Unavailable.

The MCP SDK is asynchronous and the agent loop is not, so the client lives in its own thread with its
own event loop; call() hands a request to that loop and waits for the answer.

Who uses it: agent/cli.py and evaluation/agent_eval.py (unless --no-mcp); tests pass an in-memory server.
"""

import asyncio
import json
import os
import re
import sys
import threading

from mcp import Client, StdioServerParameters

from ..ingest.fetch import ROOT
from .faults import Unavailable
from .tools import AccessDenied, NotFound

CALL_TIMEOUT = 15.0  # seconds for one MCP request; tool_runner retries a timeout of a read-only tool
# The server loads the search index and the reranker before it answers. On a fresh clone the first start also
# downloads the reranker (about 0.6 GB) and embeds the committed chunks with Gemini: minutes, not seconds.
START_TIMEOUT = 900.0


def server_params(groups=("public",)):
    """How to start the PropDoc server: this Python, the server module, and the client's access groups.
    The groups are set here, by the application, never by the model."""
    return StdioServerParameters(command=sys.executable, args=["-m", "propdoc.mcp_server.server"],
                                 env={**os.environ, "PROPDOC_GROUPS": ",".join(groups)}, cwd=str(ROOT))


def error_from(name, text):
    """Turn an error answer of the server into the exception the tool runner expects."""
    reason = re.sub(r"^.*?\b40[34]\b\s*(Forbidden|Not Found)?:?\s*", "", text, flags=re.DOTALL).strip() or text
    if re.search(r"\b403\b", text):
        return AccessDenied(reason)
    if re.search(r"\b404\b", text):
        return NotFound(reason)
    return ValueError(f"{name} on the MCP server: {text}")


class McpTools:
    """A running connection to an MCP server, usable from synchronous code."""

    def __init__(self, target=None, timeout=CALL_TIMEOUT):
        """target: StdioServerParameters (default: the PropDoc server for the public group) or an
        MCPServer object (tests, in memory)."""
        self.target, self.timeout = target or server_params(), timeout
        self._loop = self._client = self._stop = None
        self._ready, self._error = threading.Event(), None

    def __enter__(self):
        """Start the event loop thread, connect, and wait until the server has answered."""
        print("Starting the PropDoc MCP server (the first start downloads the reranker and embeds the corpus, "
              "which can take several minutes)...", file=sys.stderr, flush=True)
        self._thread = threading.Thread(target=lambda: asyncio.run(self._main()), daemon=True)
        self._thread.start()
        if not self._ready.wait(START_TIMEOUT):
            raise TimeoutError(f"the MCP server did not start in {START_TIMEOUT} s")
        if self._error:
            raise RuntimeError(f"could not connect to the MCP server: {self._error}") from self._error
        return self

    def __exit__(self, *exc):
        """Close the connection; the server subprocess ends with it."""
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(10)

    async def _main(self):
        """The thread's whole life: open the client, signal ready, wait for the stop signal."""
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        try:
            async with Client(self.target) as client:
                self._client = client
                self._tools = (await client.list_tools()).tools
                self._ready.set()
                await self._stop.wait()
        except Exception as e:  # noqa: BLE001 - reported to the caller of __enter__
            self._error = e
            self._ready.set()

    def _run(self, coro, timeout):
        """Run a coroutine on the client's loop and wait for its result."""
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout)

    def specs(self):
        """The server's tools as tool specs for the Claude API: name, description and input schema exactly
        as the server publishes them (tools/list)."""
        return [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                for t in self._tools]

    def call(self, name, arguments):
        """Call one tool on the server and return its result as a dict. Raises AccessDenied, NotFound,
        TimeoutError, Unavailable (connection lost) or ValueError (any other error answer)."""
        try:
            result = self._run(self._client.call_tool(name, arguments, read_timeout_seconds=self.timeout),
                               self.timeout + 5)
        except TimeoutError:
            raise
        except Exception as e:
            if "timed out" in str(e).lower() or "timeout" in type(e).__name__.lower():
                raise TimeoutError(f"{name}: no answer from the MCP server in {self.timeout} s") from e
            raise Unavailable("503", f"{name}: MCP connection failed: {type(e).__name__}: {e}") from e
        text = "\n".join(c.text for c in result.content if getattr(c, "type", "") == "text")
        if result.is_error:
            raise error_from(name, text)
        if result.structured_content is not None:
            return result.structured_content
        return json.loads(text)

    def functions(self):
        """{tool name: function(args model) -> dict} for every server tool, to replace the local ones in
        the table that tool_runner.execute() calls."""
        def make(name):
            return lambda args: self.call(name, args.model_dump(mode="json", exclude_none=True))
        return {t.name: make(t.name) for t in self._tools}


def merge(specs, tools, mcp):
    """Replace the local tools that the MCP server also offers: their specs come from the server
    (tools/list) and their calls go to it. The order of `specs` is kept. Returns (specs, tools)."""
    remote = {s["name"]: s for s in mcp.specs()}
    specs = [remote.get(s["name"], s) for s in specs]
    return specs, {**tools, **{k: v for k, v in mcp.functions().items() if k in tools}}
