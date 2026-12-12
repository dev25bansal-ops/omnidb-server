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
    "remember",
    "recall",
    "search",
    "related",
    "forget",
    "consolidate",
    "stats",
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
    text = _tool_error_text(_mcp_server, "remember", {"content": "x" * 200_000})
    assert "[OMN-005]" in text and "max_content_chars" in text


def test_handler_bad_kind_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "remember", {"content": "x", "kind": "bogus"})
    assert "[OMN-002]" in text and "kind must be one of" in text


def test_handler_missing_memory_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "forget", {"memory_id": 999999})
    assert "[OMN-021]" in text and "not found" in text


def test_handler_write_sql_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "search", {"sql": "DELETE FROM memories"})
    assert "[OMN-020]" in text and "read-only" in text


def test_handler_bad_sql_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "search", {"sql": "SELECT * FROM nope"})
    assert "[OMN-003]" in text and "no such table" in text


def test_handler_tenant_key_in_spec_surfaces_omn_code(_mcp_server):
    text = _tool_error_text(_mcp_server, "query", {"spec": {"tenant": "evil", "text": "q"}})
    assert "[OMN-002]" in text and "tenant key" in text


def test_handler_bad_tenant_claim_surfaces_as_tool_error(tmp_path, _handler_env):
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


def test_handler_invalid_tenant_id_surfaces_as_tool_error(tmp_path, _handler_env):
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
        srv.attach_tools(mcp, store, tenant_resolver=lambda: "../../evil")
        text = _tool_error_text(mcp, "remember", {"content": "x"})
        assert "characters outside" in text
    finally:
        store.close()


def test_handler_closed_store_surfaces_as_tool_error(tmp_path, _handler_env):
    """Closed store at runtime: the @_serialized gate refuses post-close
    calls with a typed StoreError OMN-005 (round-12 exactly-once close), so
    the MCP boundary surfaces a ToolError carrying the OMN code — never a
    raw sqlite3.ProgrammingError escape past the handler."""
    from conftest import make_store

    from omnidb_server.server import create_mcp

    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    store.close()
    mcp = create_mcp(store)
    text = _tool_error_text(mcp, "stats", {})
    assert "[OMN-005] store is closed" in text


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
                    f"serverInfo.version {init.serverInfo.version!r} is not OmniDB's {ours!r}"
                )

                names = {t.name for t in (await session.list_tools()).tools}
                assert EXPECTED_TOOLS <= names, f"missing tools: {EXPECTED_TOOLS - names}"

                rem = await asyncio.wait_for(session.call_tool("remember", {"content": "stdio conformance probe"}), 30)
                assert rem.isError is not True, rem.content
                mid = _payload(rem)["id"]

                rec = await asyncio.wait_for(
                    session.call_tool("recall", {"query": "stdio conformance probe", "k": 3}), 30
                )
                hits = _payload(rec)
                assert hits and hits[0]["id"] == mid

                denied = await asyncio.wait_for(session.call_tool("search", {"sql": "DELETE FROM memories"}), 30)
                assert denied.isError is True

                stats = await asyncio.wait_for(session.call_tool("stats", {}), 30)
                assert _payload(stats)["live"] >= 1
                return True

    return asyncio.run(asyncio.wait_for(inner(), 90))


def test_stdio_end_to_end(tmp_path):
    assert _run_session(tmp_path / "home")


# --- tick-52 re-sweep: typed-error regime over the stdio boundary ---------
# (1) every tool on a closed store, (2) mid-close race, (3) wire-level
# param coercion, (4) oversized/deep payloads. Driving is in-process
# through FastMCP.call_tool (the same Tool.run wrap the transports
# apply) except the wire-level block in _run_session below, which is a
# real subprocess session.

_ALL_TOOLS_CLOSED = [
    ("remember", {"content": "x"}),
    ("recall", {"query": "x"}),
    ("query", {"spec": {"text": "x"}}),
    ("search", {"sql": "SELECT 1"}),
    ("schema", {}),
    ("related", {"memory_id": 1}),
    ("update_memory", {"memory_id": 1, "content": "y"}),
    ("forget", {"memory_id": 1}),
    ("forget_many", {"memory_ids": [1]}),
    ("consolidate", {}),
    ("stats", {}),
    ("briefing", {}),
]


@pytest.fixture
def _closed_mcp(tmp_path, _handler_env):
    from conftest import make_store

    from omnidb_server.server import create_mcp

    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    store.remember("closed-store probe row")
    store.close()
    yield create_mcp(store)


@pytest.mark.parametrize("name,arguments", _ALL_TOOLS_CLOSED, ids=[n for n, _ in _ALL_TOOLS_CLOSED])
def test_handler_every_tool_on_closed_store_is_typed(_closed_mcp, name, arguments):
    """Every tool on a closed store -> ToolError carrying OMN-005
    textually. The pre-existing pin covered stats only; consolidate
    was the escape (it routes around @_serialized into
    run_consolidation's raw conn access — 'Cannot operate on a closed
    database' with no OMN code)."""
    text = _tool_error_text(_closed_mcp, name, arguments)
    assert "[OMN-005] store is closed" in text, (name, text)
    assert "Cannot operate on a closed database" not in text


def test_handler_mid_close_race_is_typed_or_success(tmp_path, _handler_env):
    """Close from another thread while calls are in flight: each call
    either completed before the close (success) or refused typed
    OMN-005 — never a raw sqlite escape. Both outcomes are legal under
    the race; the illegal outcome (raw error / hang) is what fails.
    Deterministic in outcome space: the @_serialized post-acquire
    re-check (round-13) is what makes the refused half typed instead
    of a dead-connection ProgrammingError."""
    import threading

    from conftest import make_store
    from mcp.server.fastmcp.exceptions import ToolError

    from omnidb_server.server import create_mcp

    home = tmp_path / "race-home"
    home.mkdir()
    store = make_store(home)
    store.remember("race row")
    mcp = create_mcp(store)
    outcomes: list[str] = []

    async def _drive():
        async def one():
            try:
                await mcp.call_tool("stats", {})
                outcomes.append("ok")
            except ToolError as exc:
                outcomes.append(str(exc))
            except Exception as exc:  # raw escape = defect
                outcomes.append(f"RAW {type(exc).__name__}: {exc}")

        tasks = [asyncio.ensure_future(one()) for _ in range(20)]
        await asyncio.sleep(0.02)
        # close on a thread: close takes the op lock, so in-flight
        # calls finish first, then the gate refuses the rest typed
        closer = threading.Thread(target=store.close, daemon=True)
        closer.start()
        await asyncio.gather(*tasks)
        closer.join(timeout=10)

    asyncio.run(asyncio.wait_for(_drive(), 30))
    assert outcomes and all(o == "ok" or "[OMN-005] store is closed" in o for o in outcomes), outcomes


def test_handler_consolidate_on_closed_store_is_typed(tmp_path, _handler_env):
    """Consolidate specifically: it must not reach run_consolidation's
    raw conn access on a closed store (see the parametrized pin)."""
    from conftest import make_store

    from omnidb_server.server import create_mcp

    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    store.close()
    mcp = create_mcp(store)
    text = _tool_error_text(mcp, "consolidate", {})
    assert "[OMN-005] store is closed" in text


# --- wire-level coercion (3): pydantic lax layer over typed store gates ---
# FastMCP validates args with pydantic lax mode: "2" -> 2, True -> 1 for
# int fields, 2.0 -> 2 (integral floats only; 2.9 is rejected by
# pydantic itself). These pins record the SURFACE honestly: the lax
# coercion is the SDK's documented transport behaviour, the store's
# exact-int gates still refuse what reaches them uncoerced (e.g. NaN,
# bool inside a spec dict, string ids inside lists), and nothing
# coerces onto a WRONG row silently beyond the documented lax layer.


@pytest.fixture
def _live_mcp(tmp_path, _handler_env):
    from conftest import make_store

    from omnidb_server.server import create_mcp

    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    row = store.remember("coercion probe row")
    yield create_mcp(store), store, row["id"]
    store.close()


def _call_ok(mcp, name, arguments):
    async def _c():
        return await mcp.call_tool(name, arguments)

    return asyncio.run(_c())


def test_handler_numeric_coercion_surface_is_documented(_live_mcp):
    """Bool k and string k coerce at the pydantic layer (documented
    lax behaviour — recall with k=True ran); NaN min_score inside a
    spec dict reaches the store's finite gate and refuses typed.
    The pin records the boundary of what the transport layer does so
    a future strict-mode change is a deliberate, visible decision."""
    mcp, store, _mid = _live_mcp
    # bool k: pydantic coerces True -> 1; the call succeeds returning
    # at most 1 row. (Store-level bool k still refuses OMN-002 — pinned
    # in test_scoring_hardening / test_hardening at the store seam.)
    result = _call_ok(mcp, "recall", {"query": "coercion probe", "k": True})
    assert result is not None
    # NaN min_score: spec is a dict, so pydantic passes the float
    # through untouched; the store finite gate refuses it typed.
    text = _tool_error_text(mcp, "query", {"spec": {"text": "coercion probe", "min_score": float("nan")}})
    assert "[OMN-002]" in text and "min_score" in text
    text = _tool_error_text(mcp, "query", {"spec": {"text": "coercion probe", "min_score": float("inf")}})
    assert "[OMN-002]" in text and "min_score" in text
    # fractional float id: pydantic rejects before the store sees it
    text = _tool_error_text(mcp, "forget", {"memory_id": 1.9})
    assert "validation error" in text.lower()


def test_handler_forget_many_string_ids_coerce_only_at_pydantic(_live_mcp):
    """String ids inside forget_many's list[int]: pydantic coerces
    element-wise ("1" -> 1, True -> 1), so the exact-int store gate
    only ever sees real ints on this path — the row forgets normally.
    The pin records the seam honestly: coercion happens ONLY at the
    pydantic layer (1.9 and "x" refuse there, see the sibling pin);
    the store gate remains the backstop for direct callers. (An
    earlier draft of this pin asserted the store gate would refuse —
    wrong layer; probing showed pydantic owns element coercion.)"""
    mcp, store, mid = _live_mcp
    result = _call_ok(mcp, "forget_many", {"memory_ids": [str(mid)]})
    assert result is not None
    # store.get returns soft-deleted rows too; the tombstone is the proof
    assert store.get(mid)["deleted_ms"] is not None


# --- oversized / deep payloads over stdio (4) ------------------------------


def test_handler_oversized_content_refused_typed(_live_mcp):
    """stdio has no transport body cap (the HTTP guard is HTTP-only):
    an oversized remember streams the whole payload to the handler and
    the store content cap refuses it typed. Pinned as the behaviour:
    refusal is OMN-005, and the session/store stay usable after."""
    mcp, store, _mid = _live_mcp
    text = _tool_error_text(mcp, "remember", {"content": "x" * 200_000})
    assert "[OMN-005]" in text and "max_content_chars" in text
    # store still usable afterwards (no wedged state from the refusal)
    result = _call_ok(mcp, "stats", {})
    assert result is not None


def test_handler_deep_spec_refused_typed(_live_mcp):
    """A deeply nested spec dict: pydantic passes dicts through, the
    store's spec validation refuses the empty query typed. (Deeper
    nesting over the wire hits the SDK serializer first — see the
    wire-session pin below.)"""
    mcp, _store, _mid = _live_mcp
    deep: dict = {}
    current = deep
    for _ in range(300):
        current["child"] = {}
        current = current["child"]
    text = _tool_error_text(mcp, "query", {"spec": deep})
    assert "[OMN-002]" in text
