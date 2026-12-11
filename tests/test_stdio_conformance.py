"""End-to-end MCP conformance smoke: spawn `python -m omnidb_server serve` as a
subprocess and drive it with the official MCP client over stdio — initialize
handshake, tools/list, successful tool calls, and error semantics.

Also pins the server-side exception boundary directly against the tool
handlers (no subprocess): every store/config/db/tenant fault must surface
as a structured MCP tool error carrying its OMN-* code — never a raw
exception escaping the handler, and never a silent success. FastMCP wraps
handler exceptions in ToolError; the pins below assert the OMN-* code (or
the documented non-code surface) survives that wrap.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")

REPO = Path(__file__).resolve().parents[1]

EXPECTED_TOOLS = {
    "remember", "recall", "search", "related",
    "forget", "consolidate", "stats",
}

# --- handler exception boundary --------------------------------------------
# Driven in-process through FastMCP.call_tool, which is the same wrap the
# transports apply: Tool.run converts any handler exception to ToolError
# ("Error executing tool X: ..."). A pin therefore asserts on the ToolError
# message: domain faults must carry their OMN-* code through the wrap.


def _tool_error_text(mcp, name, arguments):
    """Call a tool in-process; return the ToolError message.

    Fails the test if the call succeeds or raises anything but ToolError —
    a raw escape past FastMCP's wrap is exactly the defect being pinned.
    """
    from mcp.server.fastmcp.exceptions import ToolError

    async def _call():
        try:
            await mcp.call_tool(name, arguments)
        except ToolError as exc:
            return str(exc)
        raise AssertionError(f"{name} unexpectedly succeeded")

    return asyncio.run(_call())


@pytest.fixture
def _handler_env(monkeypatch):
    monkeypatch.setenv("OMNIDB_EMBEDDER", "hashing")
    monkeypatch.setenv("OMNIDB_VECTOR_INDEX", "brute")


@pytest.fixture
def _mcp_server(tmp_path, _handler_env):
    from conftest import make_store

    from omnidb_server.server import create_mcp

    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    store.remember("handler boundary probe row")
    yield create_mcp(store)
    store.close()


def test_handler_oversized_content_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "remember",
                            {"content": "x" * 200_000})
    assert "[OMN-005]" in text and "max_content_chars" in text


def test_handler_bad_kind_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "remember",
                            {"content": "x", "kind": "bogus"})
    assert "[OMN-002]" in text and "kind must be one of" in text


def test_handler_missing_memory_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "forget", {"memory_id": 999999})
    assert "[OMN-021]" in text and "not found" in text


def test_handler_write_sql_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "search",
                            {"sql": "DELETE FROM memories"})
    assert "[OMN-020]" in text and "read-only" in text


def test_handler_bad_sql_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "search",
                            {"sql": "SELECT * FROM nope"})
    assert "[OMN-003]" in text and "no such table" in text


def test_handler_tenant_key_in_spec_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "query",
                            {"spec": {"tenant": "evil", "text": "q"}})
    assert "[OMN-002]" in text and "tenant key" in text


def test_handler_bad_tenant_claim_surfaces_as_tool_error(tmp_path,
                                                         _handler_env):
    """HTTP transport path: a resolver that cannot resolve the claim.

    TenantError has no OMN-* code by design (tenancy.py: a deployment fault,
    not a store fault) — the boundary requirement is that it surfaces as a
    structured ToolError carrying the guidance, never as a raw escape or a
    silently unscoped success.
    """
    from conftest import make_store
    from mcp.server.fastmcp import FastMCP

    from omnidb_server import server as srv
    from omnidb_server.tenancy import TenantError

    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    try:
        def _no_claim():
            raise TenantError("no access token on this request")

        mcp = FastMCP("omnidb-test")
        srv.attach_tools(mcp, store, tenant_resolver=_no_claim)
        text = _tool_error_text(mcp, "remember", {"content": "x"})
        assert "no access token on this request" in text
    finally:
        store.close()


def test_handler_invalid_tenant_id_surfaces_as_tool_error(tmp_path,
                                                          _handler_env):
    """A resolver returning an unusable tenant id (e.g. a forged claim):
    validation refuses before any tenant-scoped work runs."""
    from conftest import make_store
    from mcp.server.fastmcp import FastMCP

    from omnidb_server import server as srv

    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    try:
        mcp = FastMCP("omnidb-test")
        srv.attach_tools(mcp, store,
                         tenant_resolver=lambda: "../../evil")
        text = _tool_error_text(mcp, "remember", {"content": "x"})
        assert "characters outside" in text
    finally:
        store.close()


def test_handler_closed_store_surfaces_as_tool_error(tmp_path, _handler_env):
    """Corrupt/unavailable home at runtime: the connection is gone, so the
    store raises sqlite3.ProgrammingError. It has no OMN-* code (a server
    fault, not a request fault) but must still surface as a ToolError with
    the cause — never a raw escape past the handler."""
    from conftest import make_store

    from omnidb_server.server import create_mcp

    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    store.close()
    mcp = create_mcp(store)
    text = _tool_error_text(mcp, "stats", {})
    assert "Cannot operate on a closed database" in text


def _payload(result):
    structured = getattr(result, "structuredContent", None)
    data = structured if structured is not None else json.loads(result.content[0].text)
    # FastMCP wraps non-object return schemas under a single key
    if isinstance(data, dict) and set(data) == {"result"}:
        data = data["result"]
    return data


def _run_session(home: Path) -> bool:
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO) + os.pathsep + env.get("PYTHONPATH", "")
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "omnidb_server", "serve", "--home", str(home)],
        env=env,
    )

    async def inner() -> bool:
        async with stdio_client(params) as (read, write):
            async with ClientSession(read, write) as session:
                init = await asyncio.wait_for(session.initialize(), 30)
                assert init.serverInfo.name == "omnidb"
                # The version is ours, not the mcp SDK's. FastMCP forwards no
                # version to the low-level server, whose fallback is the
                # *SDK* version -- so this advertised e.g. "1.29.1". Asserting
                # only the name is what let that stand.
                from omnidb_server import __version__ as ours
                assert init.serverInfo.version == ours, (
                    f"serverInfo.version {init.serverInfo.version!r} "
                    f"is not OmniDB's {ours!r}")

                names = {t.name for t in (await session.list_tools()).tools}
                assert EXPECTED_TOOLS <= names, f"missing tools: {EXPECTED_TOOLS - names}"

                rem = await asyncio.wait_for(
                    session.call_tool("remember", {"content": "stdio conformance probe"}), 30)
                assert rem.isError is not True, rem.content
                mid = _payload(rem)["id"]

                rec = await asyncio.wait_for(
                    session.call_tool("recall", {"query": "stdio conformance probe", "k": 3}), 30)
                hits = _payload(rec)
                assert hits and hits[0]["id"] == mid

                denied = await asyncio.wait_for(
                    session.call_tool("search", {"sql": "DELETE FROM memories"}), 30)
                assert denied.isError is True

                stats = await asyncio.wait_for(session.call_tool("stats", {}), 30)
                assert _payload(stats)["live"] >= 1
                return True

    return asyncio.run(asyncio.wait_for(inner(), 90))


def test_stdio_end_to_end(tmp_path):
    assert _run_session(tmp_path / "home")
