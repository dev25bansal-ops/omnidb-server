"""Live `run_http` smoke + `current_tenant` claim edges (`http_server.py`).

The auth contract is pinned unit-wise in tests/test_http_auth.py and the
guard's own semantics in tests/test_http_guard.py. What neither reaches is
`run_http` itself: FastMCP construction with the token verifier, tool
registration, the HttpGuard wrap, and uvicorn serving — the exact wiring a
deployed `serve-http` runs. This test stands that listener up on an
ephemeral loopback port in a thread and probes it over real HTTP:

* a well-formed authenticated `initialize` → 200
* an anonymous request → 401 (fail-closed, no default tenant)
* an oversized declared body → 413 from the guard, before auth work

Boundary audit (same fixture): malformed JSON, wrong/missing Content-Type,
missing Accept, bad Content-Length, auth-header edge cases, wrong method or
path, and malformed JSON-RPC must all answer with a structured status and
body — never a bare traceback or an HTML stack page. Assertions pin status
codes and JSON-RPC error codes/messages, never platform-specific wording.

`current_tenant`'s claim edges are pinned directly against the MCP auth
contextvar: a token without the tenant claim must raise (never fall back
to a default), and a well-formed token must resolve to its tenant.
"""
from __future__ import annotations

import http.client
import json
import socket
import threading
import time

import pytest

from omnidb_server.http_server import _TENANT_CLAIM, current_tenant, run_http
from omnidb_server.tenancy import TenantError, TenantKey, TenantRegistry, hash_key


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_ready(port: int, failures: list, timeout: float = 15.0) -> None:
    """Poll with a real HTTP probe until the ASGI app answers.

    A bare TCP connect only proves a listen backlog exists; the app may
    still be mid-lifespan. Any HTTP response (including 401) means the
    guarded app is serving.
    """
    deadline = time.monotonic() + timeout
    last_exc: BaseException | None = None
    while time.monotonic() < deadline:
        if failures:
            raise AssertionError(f"run_http thread died: {failures[0]!r}")
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=0.5)
            conn.request("GET", "/")
            resp = conn.getresponse()
            resp.read()
            conn.close()
            return
        except Exception as exc:  # not listening yet / mid-startup resets
            last_exc = exc
            time.sleep(0.05)
    raise AssertionError(f"run_http did not serve HTTP within {timeout}s: {last_exc!r}")


def _registry() -> TenantRegistry:
    return TenantRegistry(keys=(
        TenantKey(digest=hash_key("acme-secret"), tenant="acme"),))


class _StoreStub:
    """The slice of MemoryStore run_http touches before serving."""

    def __init__(self, home):
        self._home_path = home
        from omnidb_server.config import Config

        self.cfg = Config(home=home, embedder="hashing", vector_index="brute")

    def _home(self):
        return self._home_path


@pytest.fixture(scope="module")
def live_http():
    """Run ONE real guarded listener for the module's live tests.

    `run_http` blocks in uvicorn.run() with no stop handle, so a
    per-test server cannot be shut down cleanly. Scope the listener to
    the module and make the thread a daemon: it serves every live test
    and dies with the interpreter instead of leaking one bound socket
    and event loop per test.
    """
    import tempfile
    from pathlib import Path

    port = _free_port()
    store = _StoreStub(Path(tempfile.mkdtemp(prefix="omnidb-live-http-")))
    failures: list[BaseException] = []

    def serve():
        try:
            run_http(store, _registry(), host="127.0.0.1", port=port)
        except BaseException as exc:  # surfaced below, not swallowed in-thread
            failures.append(exc)

    thread = threading.Thread(target=serve, daemon=True, name="live-http-fixture")
    thread.start()
    _wait_ready(port, failures)
    return port


def _post(port, body: bytes, *, token=None, timeout=10.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    headers = {
        "Content-Type": "application/json",
        # The streamable-HTTP transport negotiates JSON vs SSE by Accept and
        # answers 406 without it — a real MCP client always sends this.
        "Accept": "application/json, text/event-stream",
    }
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    conn.request("POST", "/mcp", body=body, headers=headers)
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    return resp.status, payload


_INITIALIZE = json.dumps({
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2025-03-26",
        "capabilities": {},
        "clientInfo": {"name": "transport-smoke", "version": "0"},
    },
}).encode()


def test_run_http_authenticated_initialize_succeeds(live_http):
    status, _ = _post(live_http, _INITIALIZE, token="acme-secret")
    assert status == 200


def test_run_http_anonymous_request_is_401(live_http):
    status, _ = _post(live_http, _INITIALIZE)
    assert status == 401


def test_run_http_wrong_token_is_401(live_http):
    status, _ = _post(live_http, _INITIALIZE, token="not-the-key")
    assert status == 401


def test_run_http_oversized_body_is_413(live_http):
    # 2 MiB once, module-scoped: the guard answers 413 from the declared
    # Content-Length without reading the body, so the client must tolerate
    # the server closing with unread data (BrokenPipe/Reset on the tail).
    big = b"x" * (2 * 1024 * 1024)  # default cap is 1 MiB
    try:
        status, payload = _post(live_http, big, token="acme-secret")
    except (BrokenPipeError, ConnectionResetError):
        pytest.skip("server closed the oversized upload before replying")
    assert status == 413
    assert json.loads(payload)["error"] == "request body too large"


# --- HTTP boundary: structured errors, never a stack page -------------------
# Every probe below must answer with a status + structured body. The shared
# helper speaks raw HTTP (putrequest) so header shapes http.client would
# normally sanitize — a non-numeric Content-Length above all — reach the
# server exactly as a hostile client would send them.


def _raw_request(port, method, path, body=None, headers=None,
                 raw_headers=(), session=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest(method, path)
    for name, value in (headers or {}).items():
        conn.putheader(name, value)
    for name, value in raw_headers:
        conn.putheader(name, value)
    if session is not None:
        conn.putheader("Mcp-Session-Id", session)
    if body is not None:
        conn.putheader("Content-Length", str(len(body)))
    conn.endheaders(body)
    resp = conn.getresponse()
    payload = resp.read()
    session_id = resp.getheader("Mcp-Session-Id")
    conn.close()
    return resp.status, payload, session_id


def _auth_headers():
    return {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": "Bearer acme-secret",
    }


def _json_rpc_error(payload):
    return json.loads(payload)["error"]


def _assert_no_stack_page(payload):
    assert b"Traceback" not in payload
    assert b"<html" not in payload.lower()
    assert b"<!doctype" not in payload.lower()


def test_run_http_malformed_json_is_structured_parse_error(live_http):
    status, payload, _ = _raw_request(
        live_http, "POST", "/mcp", b"{not json", _auth_headers())
    assert status == 400
    error = _json_rpc_error(payload)
    assert error["code"] == -32700
    assert "Parse error" in error["message"]
    _assert_no_stack_page(payload)


def test_run_http_empty_body_is_structured_parse_error(live_http):
    status, payload, _ = _raw_request(
        live_http, "POST", "/mcp", b"", _auth_headers())
    assert status == 400
    assert _json_rpc_error(payload)["code"] == -32700
    _assert_no_stack_page(payload)


@pytest.mark.parametrize("content_type", [
    "application/x-www-form-urlencoded", "text/plain", None,
])
def test_run_http_wrong_or_missing_content_type_is_400(live_http, content_type):
    headers = _auth_headers()
    if content_type is None:
        del headers["Content-Type"]
    else:
        headers["Content-Type"] = content_type
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", _INITIALIZE,
                                      headers)
    assert status == 400
    assert payload == b"Invalid Content-Type header"
    _assert_no_stack_page(payload)


@pytest.mark.parametrize("headers", [
    # No Accept at all, and an Accept that cannot carry the transport.
    {"Authorization": "Bearer acme-secret",
     "Content-Type": "application/json"},
    {"Authorization": "Bearer acme-secret",
     "Content-Type": "application/json", "Accept": "text/html"},
])
def test_run_http_missing_or_wrong_accept_is_406(live_http, headers):
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", _INITIALIZE,
                                      headers)
    assert status == 406
    error = _json_rpc_error(payload)
    assert error["code"] == -32600
    assert "Not Acceptable" in error["message"]
    _assert_no_stack_page(payload)


def test_run_http_non_numeric_content_length_is_400(live_http):
    # http.client would never emit this itself; putrequest sends it verbatim.
    # The guard maps unparseable lengths to its 413 answer, but uvicorn's
    # HTTP parser rejects the malformed request first — either way the
    # contract is a structured 4xx, never a hang or a stack page.
    status, payload, _ = _raw_request(
        live_http, "POST", "/mcp", None, _auth_headers(),
        raw_headers=[("Content-Length", "abc")])
    assert status == 400
    _assert_no_stack_page(payload)


@pytest.mark.parametrize("authorization,expected", [
    ("bearer acme-secret", 200),        # scheme is case-insensitive (RFC 9110)
    ("Beareracme-secret", 401),         # no separator: not a bearer credential
    ("Basic acme-secret", 401),         # wrong scheme
    ("Bearer ", 401),                   # empty token
    ("Bearer acme-secret extra", 401),  # token with trailing junk ≠ the key
])
def test_run_http_auth_header_edges(live_http, authorization, expected):
    headers = _auth_headers()
    headers["Authorization"] = authorization
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", _INITIALIZE,
                                      headers)
    assert status == expected
    if expected == 401:
        assert json.loads(payload)["error"] == "invalid_token"
    _assert_no_stack_page(payload)


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_run_http_wrong_method_without_session_is_400(live_http, method):
    status, payload, _ = _raw_request(live_http, method, "/mcp", None,
                                      _auth_headers())
    assert status == 400
    error = _json_rpc_error(payload)
    assert error["code"] == -32600
    assert "Missing session ID" in error["message"]
    _assert_no_stack_page(payload)


def test_run_http_unknown_path_is_404(live_http):
    status, payload, _ = _raw_request(
        live_http, "POST", "/nope", _INITIALIZE, _auth_headers())
    assert status == 404
    _assert_no_stack_page(payload)


@pytest.mark.parametrize("body", [b"[1,2,3]", b'{"jsonrpc": "2.0", "id": 9}'])
def test_run_http_malformed_json_rpc_is_structured_validation_error(
        live_http, body):
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", body,
                                      _auth_headers())
    assert status == 400
    error = _json_rpc_error(payload)
    assert error["code"] == -32602
    assert "Validation error" in error["message"]
    _assert_no_stack_page(payload)


def test_run_http_tool_errors_inside_session_are_isError_results(live_http):
    """Handler faults inside a session → 200 with isError=true, never 500.

    The module fixture's store is a stub (no tools callable), so every tool
    call raises AttributeError inside the handler — a non-OMN, non-StoreError
    fault. It must still surface as a structured tool error carrying the
    cause, per the stdio boundary pinned in test_stdio_conformance.py.
    """
    _, _, session_id = _raw_request(live_http, "POST", "/mcp", _INITIALIZE,
                                    _auth_headers())
    assert session_id, "initialize must establish a session"
    _raw_request(live_http, "POST", "/mcp",
                 b'{"jsonrpc": "2.0", "method": "notifications/initialized"}',
                 _auth_headers(), session=session_id)

    call = json.dumps({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": {"name": "stats", "arguments": {}},
    }).encode()
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", call,
                                      _auth_headers(), session=session_id)
    assert status == 200
    assert b'"isError":true' in payload.replace(b" ", b"")
    assert b"Error executing tool stats" in payload
    _assert_no_stack_page(payload)

    unknown = json.dumps({
        "jsonrpc": "2.0", "id": 8, "method": "tools/call",
        "params": {"name": "nope_tool", "arguments": {}},
    }).encode()
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", unknown,
                                      _auth_headers(), session=session_id)
    assert status == 200
    assert b'"isError":true' in payload.replace(b" ", b"")
    assert b"Unknown tool" in payload
    _assert_no_stack_page(payload)


# --- current_tenant claim edges (pinned against the real auth context) -----


def _set_token(claims):
    from mcp.server.auth.middleware.auth_context import auth_context_var
    from mcp.server.auth.middleware.bearer_auth import AuthenticatedUser
    from mcp.server.auth.provider import AccessToken

    token = AccessToken(token="t", client_id="nobody", scopes=[], claims=claims)
    return auth_context_var.set(AuthenticatedUser(token))


def _clear_token(handle):
    from mcp.server.auth.middleware.auth_context import auth_context_var

    auth_context_var.reset(handle)


def test_current_tenant_resolves_claim_from_token():
    handle = _set_token({_TENANT_CLAIM: "acme"})
    try:
        assert current_tenant() == "acme"
        # A present, well-formed token wins over any default.
        assert current_tenant(default="default") == "acme"
    finally:
        _clear_token(handle)


@pytest.mark.parametrize("claims", [None, {}, {"other": "acme"},
                                    {_TENANT_CLAIM: ""}])
def test_current_tenant_raises_when_token_has_no_tenant_claim(claims):
    """Authenticated-but-claimless must raise, even if a default is offered."""
    handle = _set_token(claims)
    try:
        with pytest.raises(TenantError, match="no tenant claim"):
            current_tenant()
        with pytest.raises(TenantError, match="no tenant claim"):
            current_tenant(default="default")
    finally:
        _clear_token(handle)
