"""The PropDoc MCP server and the agent's MCP client, in memory: no subprocess, no network, no model."""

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
def mcp():
    corpus = Corpus(search=fake_search, chunks=CHUNKS, catalog=CATALOG)
    with McpTools(build_server(corpus)) as client:
        yield client


def test_the_server_offers_two_read_only_tools_with_the_versioned_descriptions(mcp):
    specs = {s["name"]: s for s in mcp.specs()}
    text = descriptions()
    assert set(specs) == {"search_docs", "get_document"}
    for name, spec in specs.items():
        assert spec["description"] == text[name]["description"]
        for param, prop in spec["input_schema"]["properties"].items():
            assert prop["description"] == text[name]["params"][param]
    assert mcp._tools[0].annotations.read_only_hint is True


def test_server_schema_has_the_same_limits_as_the_agent(mcp):
    local = {s["name"]: s["input_schema"]["properties"] for s in load_tool_specs()}
    remote = {s["name"]: s["input_schema"]["properties"] for s in mcp.specs()}
    for name, props in remote.items():
        for param, prop in props.items():
            for key in ("minLength", "maxLength", "minimum", "maximum", "pattern", "default"):
                assert prop.get(key) == local[name][param].get(key), (name, param, key)


def test_search_and_document_over_mcp(mcp):
    found = mcp.call("search_docs", {"query": "zwrot wpłat"})
    assert [h["ref"] for h in found["results"]] == ["D007#1", "D007#2"]
    doc = mcp.call("get_document", {"doc_id": "D007"})
    assert doc["other_versions"][0]["doc_id"] == "D006"


def test_403_and_404_come_back_as_the_same_exceptions(mcp):
    with pytest.raises(AccessDenied, match="licence"):
        mcp.call("get_document", {"doc_id": "D025"})
    with pytest.raises(NotFound):
        mcp.call("get_document", {"doc_id": "D021"})


def test_the_server_validates_arguments_itself(mcp):
    for bad in ({"query": "x"}, {"query": "zwrot", "k": 50}, {"query": "zwrot", "doc_type": "sql"}):
        with pytest.raises(ValueError):
            mcp.call("search_docs", bad)
    with pytest.raises(ValueError):
        mcp.call("get_document", {"doc_id": "../../etc/passwd"})


def test_groups_are_set_by_the_server_not_by_the_caller():
    chunks = [chunk("D007", 1, access=("staff",)), chunk("D007", 2)]
    corpus = Corpus(search=lambda q, f=None: chunks, chunks=chunks, catalog=CATALOG, groups=("public",))
    with McpTools(build_server(corpus)) as mcp:
        refs = [h["ref"] for h in mcp.call("search_docs", {"query": "zwrot", "groups": "staff"})["results"]]
        assert refs == ["D007#2"]  # an extra "groups" argument never reaches the code


def test_catalogue_resource_says_what_this_client_may_read(mcp):
    import asyncio
    result = asyncio.run_coroutine_threadsafe(mcp._client.read_resource("propdoc://documents"), mcp._loop).result(10)
    rows = {r["doc_id"]: r["access"] for r in json.loads(result.contents[0].text)}
    assert rows == {"D006": "readable", "D007": "readable", "D021": "not indexed", "D025": "forbidden by licence"}


def test_error_texts_map_to_exceptions():
    assert isinstance(error_from("get_document", "Error executing tool get_document: 403 Forbidden: no"), AccessDenied)
    assert isinstance(error_from("get_document", "404 Not Found: D099"), NotFound)
    assert isinstance(error_from("search_docs", "invalid arguments: k"), ValueError)


def test_the_agent_tool_runner_works_over_mcp(mcp, tmp_path):
    specs, tools = merge(load_tool_specs(), make_tools(Corpus(catalog=CATALOG), Reports(tmp_path)), mcp)
    assert [s["name"] for s in specs] == [s["name"] for s in load_tool_specs()]
    guard = make_guard("confirm", lambda n, a: False, SAID)
    denied = execute("get_document", {"doc_id": "D025"}, tools, guard)
    assert denied["status"] == "denied" and "403" in denied["result"]
    ok = execute("search_docs", {"query": "zwrot wpłat"}, tools, guard)
    assert ok["status"] == "ok" and json.loads(ok["result"])["results"][0]["ref"] == "D007#1"
    assert execute("calculate", {"expression": "2*3"}, tools, guard)["status"] == "ok"  # still local


def test_local_models_are_what_the_server_validates_with():
    assert SearchArgs.model_fields["k"].metadata and DocArgs.model_fields["doc_id"].metadata
