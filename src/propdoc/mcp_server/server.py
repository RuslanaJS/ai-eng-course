"""The PropDoc MCP server: the corpus search and the document catalogue as MCP tools.

    make mcp                                   # start it on stdio (for Claude Desktop or another MCP client)
    PROPDOC_GROUPS=public make mcp             # the access groups of the client, set by whoever starts it
    make mcp-http                              # streamable HTTP on http://127.0.0.1:8765/mcp, for many clients

What it serves:
    tool search_docs           fragments of laws and NBP reports (the HW2 hybrid search with reranking)
    tool get_document          the catalogue record of one document and its other versions
    tool price_stats           transaction prices per m2 and numbers of sales by city and quarter (GUS, HW4)
    resource propdoc://documents   the catalogue: every document, its version and whether it can be served
All tools are read-only. The descriptions are the same versioned texts the agent uses
(prompts/agent_tools_vN.json), so every client sees the same contract.

Restrictions, enforced here and not by any client or prompt:
    - arguments are validated with the agent's own Pydantic models (tools.ARGS): length limits, k from
      1 to 8, a document id of the form D000; unknown arguments never reach the code
    - no file paths, no SQL from the caller, no shell: a tool can only search the index, read the catalogue
      and ask the price table through white-listed arguments (prices/query.py builds the SQL)
    - access groups come from the PROPDOC_GROUPS environment variable, set when the server is started,
      never from a tool argument, so a prompt cannot raise them; chunks of other groups are not returned.
      Over HTTP every client of one server shares its groups: a client with other rights needs a server
      started with other groups
    - over HTTP the Host header must be one of PROPDOC_MCP_ALLOWED_HOSTS (DNS rebinding protection), and in
      docker compose the server is reachable only inside the compose network, not from the host
    - documents whose licence does not allow serving them answer "403 Forbidden"; documents that are
      not in the corpus answer "404 Not Found"; the client sees these as errors (isError)

Who uses it: agent/mcp_client.py starts it as a subprocess, or connects to it over HTTP (PROPDOC_MCP_URL),
and calls its tools for the agent; tests build it in memory with build_server(fake corpus). Nothing is
printed to stdout: on stdio, stdout carries the protocol; logs go to stderr.
"""

import argparse
import json
import logging
import os
import sys
from typing import Annotated, Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from mcp_types import ToolAnnotations
from pydantic import Field, ValidationError

from ..agent.prompts import TOOLS
from ..agent.tools import AccessDenied, Corpus, DocArgs, NotFound, SearchArgs, readable
from ..ingest.fetch import ROOT
from ..prices.query import QUARTER, City, PriceArgs, default_table

log = logging.getLogger("propdoc.mcp")
SERVED = ("search_docs", "get_document", "price_stats")
HTTP_HOST, HTTP_PORT, HTTP_PATH = "127.0.0.1", 8765, "/mcp"
READ_ONLY = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)


def descriptions(version=TOOLS):
    """The tool and parameter descriptions from prompts/<version>.json, the same file the agent reads."""
    return json.loads((ROOT / "prompts" / f"{version}.json").read_text(encoding="utf-8"))


def groups_from_env():
    """The client's access groups from PROPDOC_GROUPS (comma-separated), "public" by default."""
    return tuple(g.strip() for g in os.getenv("PROPDOC_GROUPS", "public").split(",") if g.strip())


def validated(model, **raw):
    """Check the arguments with the agent's Pydantic model; an invalid call becomes a ToolError the
    client can show to the model."""
    try:
        return model(**{k: v for k, v in raw.items() if v is not None})
    except ValidationError as e:
        err = e.errors()[0]
        raise ToolError(f"invalid arguments: {'.'.join(map(str, err['loc']))}: {err['msg']}") from None


def build_server(corpus, version=TOOLS, prices=None):
    """An MCPServer with the three read-only tools and the catalogue resource over `corpus`
    (a tools.Corpus; its groups decide what this client may read) and `prices` (a prices.query.PriceTable;
    by default the committed table, loaded on the first call)."""
    text = descriptions(version)
    server = MCPServer("propdoc", instructions="Polish housing documents: laws on buying property and NBP "
                                               "price reports. Read-only; every result carries a ref to cite.")
    p = {name: text[name]["params"] for name in SERVED}

    def search_docs(
        query: Annotated[str, Field(min_length=2, max_length=300, description=p["search_docs"]["query"])],
        k: Annotated[int, Field(ge=1, le=8, description=p["search_docs"]["k"])] = 4,
        include_superseded: Annotated[bool, Field(description=p["search_docs"]["include_superseded"])] = False,
        doc_type: Annotated[Literal["law", "report", "guide"] | None,
                            Field(description=p["search_docs"]["doc_type"])] = None,
    ) -> dict:
        """Search the corpus (the description the model reads is set from the prompts file)."""
        args = validated(SearchArgs, query=query, k=k, include_superseded=include_superseded, doc_type=doc_type)
        result = corpus.search_docs(args)
        log.info("search_docs %r -> %d results", args.query, len(result["results"]))
        return result

    def get_document(
        doc_id: Annotated[str, Field(pattern=r"^D\d{3}$", description=p["get_document"]["doc_id"])],
    ) -> dict:
        """One catalogue record (the description the model reads is set from the prompts file)."""
        args = validated(DocArgs, doc_id=doc_id)
        try:
            return corpus.get_document(args)
        except AccessDenied as e:
            log.info("get_document %s -> 403", args.doc_id)
            raise ToolError(f"403 Forbidden: {e}") from None
        except NotFound as e:
            raise ToolError(f"404 Not Found: {e}") from None

    def price_stats(
        cities: Annotated[list[City], Field(min_length=1, max_length=6, description=p["price_stats"]["cities"])],
        metric: Annotated[Literal["median_price_m2", "mean_price_m2", "deals"],
                          Field(description=p["price_stats"]["metric"])] = "median_price_m2",
        market: Annotated[Literal["all", "primary", "secondary"], Field(description=p["price_stats"]["market"])] = "all",
        from_quarter: Annotated[str | None, Field(pattern=QUARTER, description=p["price_stats"]["from_quarter"])] = None,
        to_quarter: Annotated[str | None, Field(pattern=QUARTER, description=p["price_stats"]["to_quarter"])] = None,
    ) -> dict:
        """Prices from the table (the description the model reads is set from the prompts file)."""
        args = validated(PriceArgs, cities=cities, metric=metric, market=market, from_quarter=from_quarter,
                         to_quarter=to_quarter)
        try:
            return (prices or default_table()).price_stats(args)
        except ValueError as e:  # too many rows: the caller should narrow the question
            raise ToolError(str(e)) from None

    server.add_tool(search_docs, name="search_docs", description=text["search_docs"]["description"],
                    annotations=READ_ONLY)
    server.add_tool(get_document, name="get_document", description=text["get_document"]["description"],
                    annotations=READ_ONLY)
    server.add_tool(price_stats, name="price_stats", description=text["price_stats"]["description"],
                    annotations=READ_ONLY)

    @server.resource("propdoc://documents", mime_type="application/json",
                     description="The catalogue: id, title, type, version and whether this client can read it.")
    def documents() -> str:
        """Every document of the manifest with what this client may do with it."""
        indexed = {}
        for c in corpus.chunks:
            indexed.setdefault(c["doc_id"], readable(c, corpus.groups))
        rows = []
        for doc_id, row in corpus.catalog.items():
            if row["license_status"] == "restricted":
                access = "forbidden by licence"
            elif doc_id not in indexed:
                access = "not indexed"
            else:
                access = "readable" if indexed[doc_id] else "other group"
            rows.append({"doc_id": doc_id, "title": row["title"], "doc_type": row["doc_type"],
                         "version": row["period_or_version"], "access": access})
        return json.dumps(rows, ensure_ascii=False)

    return server


def allowed_hosts(port):
    """The Host header values the HTTP server accepts: PROPDOC_MCP_ALLOWED_HOSTS (comma-separated, e.g.
    "mcp:*" in docker compose) or, by default, only this machine."""
    hosts = os.getenv("PROPDOC_MCP_ALLOWED_HOSTS", "")
    return [h.strip() for h in hosts.split(",") if h.strip()] or [f"127.0.0.1:{port}", f"localhost:{port}"]


def main(argv=None):
    """Start the server with the real corpus, on stdio (default) or on streamable HTTP. The search index
    and the reranker are loaded before the first request, so that the first call does not time out."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default=os.getenv("PROPDOC_MCP_HOST", HTTP_HOST),
                        help="0.0.0.0 inside a container, so that other containers can reach it")
    parser.add_argument("--port", type=int, default=int(os.getenv("PROPDOC_MCP_PORT", HTTP_PORT)))
    args = parser.parse_args(argv)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    corpus = Corpus(groups=groups_from_env())
    log.info("loading the search index for groups %s", corpus.groups)
    corpus.search  # noqa: B018 - load now, not inside the first tool call
    server = build_server(corpus)
    if args.transport == "stdio":
        server.run()
        return
    security = TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                         allowed_hosts=allowed_hosts(args.port), allowed_origins=[])
    log.info("serving on http://%s:%d%s, Host allowed: %s", args.host, args.port, HTTP_PATH,
             security.allowed_hosts)
    server.run("streamable-http", host=args.host, port=args.port, streamable_http_path=HTTP_PATH,
               transport_security=security)


if __name__ == "__main__":
    main()
