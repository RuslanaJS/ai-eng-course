"""The PropDoc MCP server and the agent's MCP client, in memory: no subprocess, no network, no model.

The client is async, so these tests are coroutines run by the anyio pytest plugin (installed with the MCP
SDK) on asyncio; the `mcp` fixture keeps one connection open for a test."""

import json

import pytest

from propdoc.agent.mcp_client import McpTools, error_from, merge
from propdoc.agent.prompts import load_tool_specs
from propdoc.agent.tool_runner import execute, make_guard
from propdoc.agent.tools import (
    AccessDenied,
    Corpus,
    DocArgs,
    NotFound,
    Reports,
    SearchArgs,
    make_tools,
)
from propdoc.mcp_server.server import build_server, descriptions
from tests.test_agent import CATALOG, CHUNKS, SAID, chunk, fake_search


@pytest.fixture
def anyio_backend():
    """Run the async tests on asyncio, the loop the agent uses."""
    return "asyncio"


@pytest.fixture
async def mcp():
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    async with McpTools(build_server(corpus)) as client:
        yield client


@pytest.mark.anyio
async def test_the_server_offers_three_read_only_tools_with_the_versioned_descriptions(mcp):
    specs = {s["name"]: s for s in mcp.specs()}
    text = descriptions()
    assert set(specs) == {"search_docs", "get_document", "price_stats"}
    for name, spec in specs.items():
        assert spec["description"] == text[name]["description"]
        for param, prop in spec["input_schema"]["properties"].items():
            assert prop["description"] == text[name]["params"][param]
    assert mcp._tools[0].annotations.read_only_hint is True


@pytest.mark.anyio
async def test_server_schema_has_the_same_limits_as_the_agent(mcp):
    local = {s["name"]: s["input_schema"]["properties"] for s in load_tool_specs()}
    remote = {s["name"]: s["input_schema"]["properties"] for s in mcp.specs()}
    for name, props in remote.items():
        for param, prop in props.items():
            for key in ("minLength", "maxLength", "minimum", "maximum", "pattern", "default"):
                assert prop.get(key) == local[name][param].get(key), (name, param, key)


@pytest.mark.anyio
async def test_search_and_document_over_mcp(mcp):
    found = await mcp.call("search_docs", {"query": "zwrot wpłat"})
    assert [h["ref"] for h in found["results"]] == ["D007#1", "D007#2"]
    doc = await mcp.call("get_document", {"doc_id": "D007"})
    assert doc["other_versions"][0]["doc_id"] == "D006"


@pytest.mark.anyio
async def test_403_and_404_come_back_as_the_same_exceptions(mcp):
    with pytest.raises(AccessDenied, match="licence"):
        await mcp.call("get_document", {"doc_id": "D025"})
    with pytest.raises(NotFound):
        await mcp.call("get_document", {"doc_id": "D021"})


@pytest.mark.anyio
async def test_the_server_validates_arguments_itself(mcp):
    for bad in ({"query": "x"}, {"query": "zwrot", "k": 50}, {"query": "zwrot", "doc_type": "sql"}):
        with pytest.raises(ValueError):
            await mcp.call("search_docs", bad)
    with pytest.raises(ValueError):
        await mcp.call("get_document", {"doc_id": "../../etc/passwd"})


@pytest.mark.anyio
async def test_groups_are_set_by_the_server_not_by_the_caller():
    chunks = [chunk("D007", 1, access=("staff",)), chunk("D007", 2)]
    corpus = Corpus(search=lambda q, f=None: chunks, chunks=chunks, catalog=CATALOG, groups=("public",))
    async with McpTools(build_server(corpus)) as mcp:
        found = await mcp.call("search_docs", {"query": "zwrot", "groups": "staff"})
        refs = [h["ref"] for h in found["results"]]
        assert refs == ["D007#2"]  # an extra "groups" argument never reaches the code


@pytest.mark.anyio
async def test_catalogue_resource_says_what_this_client_may_read(mcp):
    rows = {r["doc_id"]: r["access"] for r in json.loads(await mcp.read("propdoc://documents"))}
    assert rows == {"D006": "readable", "D007": "readable", "D021": "not indexed", "D025": "forbidden by licence"}


def test_error_texts_map_to_exceptions():
    assert isinstance(error_from("get_document", "Error executing tool get_document: 403 Forbidden: no"), AccessDenied)
    assert isinstance(error_from("get_document", "404 Not Found: D099"), NotFound)
    assert isinstance(error_from("search_docs", "invalid arguments: k"), ValueError)


@pytest.mark.anyio
async def test_the_agent_tool_runner_works_over_mcp(mcp, tmp_path):
    specs, tools = merge(load_tool_specs(), make_tools(Corpus(catalog=CATALOG), Reports(tmp_path)), mcp)
    assert [s["name"] for s in specs] == [s["name"] for s in load_tool_specs()]
    guard = make_guard("confirm", lambda n, a: False, SAID)
    denied = await execute("get_document", {"doc_id": "D025"}, tools, guard)
    assert denied["status"] == "denied" and "403" in denied["result"]
    ok = await execute("search_docs", {"query": "zwrot wpłat"}, tools, guard)
    assert ok["status"] == "ok" and json.loads(ok["result"])["results"][0]["ref"] == "D007#1"
    assert (await execute("calculate", {"expression": "2*3"}, tools, guard))["status"] == "ok"  # still local


def test_local_models_are_what_the_server_validates_with():
    assert SearchArgs.model_fields["k"].metadata and DocArgs.model_fields["doc_id"].metadata


@pytest.mark.anyio
async def test_the_same_tools_over_streamable_http():
    """The transport of docker compose: a real HTTP server on localhost, the client connects by URL.
    A Host header that is not allowed is refused (DNS rebinding protection)."""
    import socket

    import anyio
    import httpx
    import uvicorn
    from mcp.server.transport_security import TransportSecuritySettings

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    security = TransportSecuritySettings(enable_dns_rebinding_protection=True,
                                         allowed_hosts=[f"127.0.0.1:{port}"], allowed_origins=[])
    app = build_server(corpus).streamable_http_app(streamable_http_path="/mcp", transport_security=security,
                                                   host="127.0.0.1")
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    async with anyio.create_task_group() as tg:
        tg.start_soon(server.serve)
        while not server.started:
            await anyio.sleep(0.05)
        try:
            async with McpTools(f"http://127.0.0.1:{port}/mcp") as mcp:
                found = await mcp.call("search_docs", {"query": "zwrot wpłat"})
                assert [h["ref"] for h in found["results"]] == ["D007#1", "D007#2"]
                with pytest.raises(AccessDenied):
                    await mcp.call("get_document", {"doc_id": "D025"})
            async with httpx.AsyncClient() as http:
                foreign = await http.post(f"http://127.0.0.1:{port}/mcp", json={}, headers={"Host": "evil.example"})
            assert foreign.status_code in (400, 403, 421)
        finally:
            server.should_exit = True


@pytest.mark.anyio
async def test_price_stats_over_mcp(tmp_path, monkeypatch):
    from tests.test_prices import small_table
    _, prices = small_table(tmp_path, monkeypatch)
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    async with McpTools(build_server(corpus, prices=prices)) as mcp:
        result = await mcp.call("price_stats", {"cities": ["Kraków"], "market": "primary",
                                                "from_quarter": "2025-Q4"})
        assert result["rows"][0]["ref"] == "GUS:Kraków:2025-Q4:primary" and result["licence"] == "CC BY 4.0"
        for bad in ({"cities": ["Lublin"]}, {"cities": ["Kraków"], "metric": "price"},
                    {"cities": ["Kraków"], "from_quarter": "2025'; DROP TABLE transactions; --"}):
            with pytest.raises(ValueError):
                await mcp.call("price_stats", bad)
        extra = await mcp.call("price_stats", {"cities": ["Kraków"], "query": "SELECT 1"})
        assert extra == await mcp.call("price_stats", {"cities": ["Kraków"]})  # an extra argument never reaches the code
