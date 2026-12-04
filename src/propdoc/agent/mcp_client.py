"""The agent as an MCP client: the tools search_docs and get_document come from the PropDoc MCP server.

    async with McpTools() as mcp:           # PROPDOC_MCP_URL set: connect over streamable HTTP;
                                            # otherwise start mcp_server/server.py as a subprocess (stdio)
        specs = mcp.specs()                 # tools/list: names, descriptions, schemas from the server
        tools = {**make_tools(...), **mcp.functions()}
        ...                                 # the agent runs as before; these two tools now go over MCP

How it fits: tool_runner.execute() still validates the arguments, injects faults, retries and checks
the result format; only the last step, "call the tool", becomes an MCP request. The server's answers
map back to the same exceptions as the local tools: "403 Forbidden" -> AccessDenied, "404 Not Found"
-> NotFound, a timeout -> TimeoutError (retried by the runner), a lost connection -> Unavailable.

Three ways to reach a server (the `target`):
    a URL "http://mcp:8765/mcp"      a running server over streamable HTTP (docker compose, make mcp-http)
    StdioServerParameters            a subprocess for this client only (make ask-agent, make eval-agent)
    an MCPServer object              in memory, in the tests
One connection serves many requests at once: the agent loop and the API await calls concurrently.

Who uses it: agent/cli.py, agent/chat.py and evaluation/agent_eval.py (unless --no-mcp); tests pass an
in-memory server.
"""

import contextlib
import json
import os
import re
import sys

from mcp import Client, StdioServerParameters

from ..ingest.fetch import ROOT
from .faults import Unavailable
from .tools import AccessDenied, NotFound

CALL_TIMEOUT = 15.0  # seconds for one MCP request; tool_runner retries a timeout of a read-only tool
URL_ENV = "PROPDOC_MCP_URL"  # set it to use a running server over HTTP instead of a subprocess


def server_params(groups=("public",)):
    """How to start the PropDoc server as a subprocess: this Python, the server module, and the client's
    access groups. The groups are set here, by the application, never by the model."""
    return StdioServerParameters(command=sys.executable, args=["-m", "propdoc.mcp_server.server"],
                                 env={**os.environ, "PROPDOC_GROUPS": ",".join(groups)}, cwd=str(ROOT))


def default_target(groups=("public",)):
    """The server to use: the URL in PROPDOC_MCP_URL if it is set (its groups were set when that server
    was started), otherwise a subprocess for these groups."""
    return os.getenv(URL_ENV) or server_params(groups)


def error_from(name, text):
    """Turn an error answer of the server into the exception the tool runner expects."""
    reason = re.sub(r"^.*?\b40[34]\b\s*(Forbidden|Not Found)?:?\s*", "", text, flags=re.DOTALL).strip() or text
    if re.search(r"\b403\b", text):
        return AccessDenied(reason)
    if re.search(r"\b404\b", text):
        return NotFound(reason)
    return ValueError(f"{name} on the MCP server: {text}")


class McpTools:
    """An open connection to an MCP server: `async with McpTools(target) as mcp`."""

    def __init__(self, target=None, timeout=CALL_TIMEOUT):
        """target: a URL, StdioServerParameters or an MCPServer object (see the module docstring);
        default: default_target()."""
        self.target, self.timeout = target or default_target(), timeout
        self._stack = self._client = None
        self._tools = []

    async def __aenter__(self):
        """Connect (a subprocess first loads the search index, which can take minutes on a fresh clone)
        and read the server's tool list."""
        if isinstance(self.target, StdioServerParameters):
            print("Starting the PropDoc MCP server (the first start downloads the reranker and embeds the "
                  "corpus, which can take several minutes)...", file=sys.stderr, flush=True)
        self._stack = contextlib.AsyncExitStack()
        try:
            self._client = await self._stack.enter_async_context(Client(self.target))
            self._tools = (await self._client.list_tools()).tools
        except Exception as e:
            await self._stack.aclose()
            raise RuntimeError(f"could not connect to the MCP server: {type(e).__name__}: {e}") from e
        return self

    async def __aexit__(self, *exc):
        """Close the connection; a subprocess server ends with it."""
        await self._stack.aclose()

    def specs(self):
        """The server's tools as tool specs for the Claude API: name, description and input schema exactly
        as the server publishes them (tools/list)."""
        return [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
                for t in self._tools]

    async def call(self, name, arguments):
        """Call one tool on the server and return its result as a dict. Raises AccessDenied, NotFound,
        TimeoutError, Unavailable (connection lost) or ValueError (any other error answer)."""
        try:
            result = await self._client.call_tool(name, arguments, read_timeout_seconds=self.timeout)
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

    async def read(self, uri):
        """The text of one resource of the server, e.g. the catalogue propdoc://documents."""
        result = await self._client.read_resource(uri)
        return result.contents[0].text

    def functions(self):
        """{tool name: async function(args model) -> dict} for every server tool, to replace the local ones
        in the table that tool_runner.execute() calls."""
        def make(name):
            async def call(args):
                """Send the validated arguments of this tool to the server."""
                return await self.call(name, args.model_dump(mode="json", exclude_none=True))
            return call
        return {t.name: make(t.name) for t in self._tools}


def merge(specs, tools, mcp):
    """Replace the local tools that the MCP server also offers: their specs come from the server
    (tools/list) and their calls go to it. The order of `specs` is kept. Returns (specs, tools)."""
    remote = {s["name"]: s for s in mcp.specs()}
    specs = [remote.get(s["name"], s) for s in specs]
    return specs, {**tools, **{k: v for k, v in mcp.functions().items() if k in tools}}
