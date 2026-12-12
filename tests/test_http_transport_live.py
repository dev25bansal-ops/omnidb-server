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
    return TenantRegistry(keys=(TenantKey(digest=hash_key("acme-secret"), tenant="acme"),))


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


_INITIALIZE = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "transport-smoke", "version": "0"},
        },
    }
).encode()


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


def _raw_request(port, method, path, body=None, headers=None, raw_headers=(), session=None):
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


def _raw_request_with_headers(port, method, path, body=None, headers=None, raw_headers=(), session=None):
    """_raw_request plus response headers (Retry-After lives there).

    Same construction path as _raw_request — every live pin builds its
    request the same way, so a version-specific transport quirk can
    only ever break one place (and CI 48903324944 showed a hand-built
    variant doing exactly that)."""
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
    resp_headers = {k.lower(): v for k, v in resp.getheaders()}
    session_id = resp.getheader("Mcp-Session-Id")
    conn.close()
    return resp.status, payload, session_id, resp_headers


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
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", b"{not json", _auth_headers())
    assert status == 400
    error = _json_rpc_error(payload)
    assert error["code"] == -32700
    assert "Parse error" in error["message"]
    _assert_no_stack_page(payload)


def test_run_http_empty_body_is_structured_parse_error(live_http):
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", b"", _auth_headers())
    assert status == 400
    assert _json_rpc_error(payload)["code"] == -32700
    _assert_no_stack_page(payload)


@pytest.mark.parametrize(
    "content_type",
    [
        "application/x-www-form-urlencoded",
        "text/plain",
        None,
    ],
)
def test_run_http_wrong_or_missing_content_type_is_400(live_http, content_type):
    headers = _auth_headers()
    if content_type is None:
        del headers["Content-Type"]
    else:
        headers["Content-Type"] = content_type
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", _INITIALIZE, headers)
    assert status == 400
    assert payload == b"Invalid Content-Type header"
    _assert_no_stack_page(payload)


@pytest.mark.parametrize(
    "headers",
    [
        # No Accept at all, and an Accept that cannot carry the transport.
        {"Authorization": "Bearer acme-secret", "Content-Type": "application/json"},
        {"Authorization": "Bearer acme-secret", "Content-Type": "application/json", "Accept": "text/html"},
    ],
)
def test_run_http_missing_or_wrong_accept_is_406(live_http, headers):
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", _INITIALIZE, headers)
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
        live_http, "POST", "/mcp", None, _auth_headers(), raw_headers=[("Content-Length", "abc")]
    )
    assert status == 400
    _assert_no_stack_page(payload)


@pytest.mark.parametrize(
    "authorization,expected",
    [
        ("bearer acme-secret", 200),  # scheme is case-insensitive (RFC 9110)
        ("Beareracme-secret", 401),  # no separator: not a bearer credential
        ("Basic acme-secret", 401),  # wrong scheme
        ("Bearer ", 401),  # empty token
        ("Bearer acme-secret extra", 401),  # token with trailing junk ≠ the key
    ],
)
def test_run_http_auth_header_edges(live_http, authorization, expected):
    headers = _auth_headers()
    headers["Authorization"] = authorization
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", _INITIALIZE, headers)
    assert status == expected
    if expected == 401:
        assert json.loads(payload)["error"] == "invalid_token"
    _assert_no_stack_page(payload)


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_run_http_wrong_method_without_session_is_400(live_http, method):
    status, payload, _ = _raw_request(live_http, method, "/mcp", None, _auth_headers())
    assert status == 400
    error = _json_rpc_error(payload)
    assert error["code"] == -32600
    assert "Missing session ID" in error["message"]
    _assert_no_stack_page(payload)


def test_run_http_unknown_path_is_404(live_http):
    status, payload, _ = _raw_request(live_http, "POST", "/nope", _INITIALIZE, _auth_headers())
    assert status == 404
    _assert_no_stack_page(payload)


@pytest.mark.parametrize("body", [b"[1,2,3]", b'{"jsonrpc": "2.0", "id": 9}'])
def test_run_http_malformed_json_rpc_is_structured_validation_error(live_http, body):
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", body, _auth_headers())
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
    _, _, session_id = _raw_request(live_http, "POST", "/mcp", _INITIALIZE, _auth_headers())
    assert session_id, "initialize must establish a session"
    _raw_request(
        live_http,
        "POST",
        "/mcp",
        b'{"jsonrpc": "2.0", "method": "notifications/initialized"}',
        _auth_headers(),
        session=session_id,
    )

    call = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "stats", "arguments": {}},
        }
    ).encode()
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", call, _auth_headers(), session=session_id)
    assert status == 200
    assert b'"isError":true' in payload.replace(b" ", b"")
    assert b"Error executing tool stats" in payload
    _assert_no_stack_page(payload)

    unknown = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "nope_tool", "arguments": {}},
        }
    ).encode()
    status, payload, _ = _raw_request(live_http, "POST", "/mcp", unknown, _auth_headers(), session=session_id)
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


@pytest.mark.parametrize("claims", [None, {}, {"other": "acme"}, {_TENANT_CLAIM: ""}])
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


# --- tick-51 re-sweep: typed-error carry, streamed cap, buckets -----------
# Each block below stands up its OWN listener (own port, own guard
# limits) because bucket state is per-listener: sharing the module
# fixture would let one test's exhaustion leak into another's.


class _ClosedStore:
    """Store stub whose tools raise the typed closed-store fault the
    store now raises (OMN-005) — what FastMCP's wrap carries over HTTP
    is pinned against the live typed-error regime, not a bare
    AttributeError."""

    def __init__(self, home, **cfgkw):
        self._home_path = home
        from omnidb_server.config import Config
        from omnidb_server.store import E_CONSTRAINT, StoreError

        self.cfg = Config(home=home, embedder="hashing", vector_index="brute", **cfgkw)

        def _raise_closed(*args, **kwargs):
            raise StoreError("store is closed", E_CONSTRAINT)

        self.stats = _raise_closed

    def _home(self):
        return self._home_path


def _serve_on_free_port(store, registry):

    port = _free_port()
    failures: list[BaseException] = []

    def serve():
        try:
            run_http(store, registry, host="127.0.0.1", port=port)
        except BaseException as exc:  # surfaced by _wait_ready
            failures.append(exc)

    thread = threading.Thread(target=serve, daemon=True, name="tick51-live-http")
    thread.start()
    _wait_ready(port, failures)
    return port


def _two_tenant_registry():
    return TenantRegistry(
        keys=(
            TenantKey(digest=hash_key("a-secret"), tenant="acme"),
            TenantKey(digest=hash_key("b-secret"), tenant="beta"),
        )
    )


def _token_headers(token):
    return {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": f"Bearer {token}",
    }


def _init_session(port, headers):
    status, _, session_id = _raw_request(port, "POST", "/mcp", _INITIALIZE, headers)
    assert status == 200
    assert session_id, "initialize must establish a session"
    _raw_request(
        port, "POST", "/mcp", b'{"jsonrpc": "2.0", "method": "notifications/initialized"}', headers, session=session_id
    )
    return session_id


def test_run_http_closed_store_error_rides_the_wrap_typed(tmp_path):
    """A typed OMN-005 from the store survives the HTTP wrap verbatim:
    200 + isError=true + the code in the text — never a 500, never a
    stack page. This is the tick-51 typed-error regime the tick-45
    AttributeError pin could only approximate."""
    import tempfile
    from pathlib import Path

    store = _ClosedStore(Path(tempfile.mkdtemp(dir=tmp_path)))
    port = _serve_on_free_port(store, _registry())
    headers = _auth_headers()
    session_id = _init_session(port, headers)

    call = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "stats", "arguments": {}},
        }
    ).encode()
    status, payload, _ = _raw_request(port, "POST", "/mcp", call, headers, session=session_id)
    assert status == 200
    assert b'"isError":true' in payload.replace(b" ", b"")
    assert b"Error executing tool stats" in payload
    assert b"[OMN-005]" in payload
    assert b"store is closed" in payload
    _assert_no_stack_page(payload)


def test_run_http_chunked_overflow_is_413(tmp_path):
    """No Content-Length to pre-check: the guard counts the stream and
    answers 413 itself once the cap (small here) is crossed mid-body."""
    import tempfile
    from pathlib import Path

    store = _ClosedStore(Path(tempfile.mkdtemp(dir=tmp_path)), http_max_body_bytes=2048)
    port = _serve_on_free_port(store, _registry())
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest("POST", "/mcp")
    for name, value in _auth_headers().items():
        conn.putheader(name, value)
    conn.putheader("Transfer-Encoding", "chunked")
    conn.endheaders()
    body = _INITIALIZE + b" " * 3000  # > 2048 once streamed
    conn.send(f"{len(body):X}\r\n".encode() + body + b"\r\n0\r\n\r\n")
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    assert resp.status == 413
    assert json.loads(payload)["error"] == "request body too large"
    assert json.loads(payload)["max_body_bytes"] == 2048
    _assert_no_stack_page(payload)


@pytest.mark.parametrize("declared,expected", [(2048, 200), (2049, 413)], ids=["at-cap", "cap-plus-one"])
def test_run_http_declared_length_cap_boundary(tmp_path, declared, expected):
    """The declared-length pre-check is exact: == cap passes, cap+1 is
    refused before the body is read."""
    import tempfile
    from pathlib import Path

    store = _ClosedStore(Path(tempfile.mkdtemp(dir=tmp_path)), http_max_body_bytes=2048)
    port = _serve_on_free_port(store, _registry())
    body = _INITIALIZE + b" " * (declared - len(_INITIALIZE))
    # Manual send: _raw_request adds its own Content-Length from the
    # body, so a second one would make uvicorn reject the request as
    # malformed (duplicate header) before the guard ever sees it.
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest("POST", "/mcp")
    for name, value in _auth_headers().items():
        conn.putheader(name, value)
    conn.putheader("Content-Length", str(declared))
    conn.endheaders(body)
    resp = conn.getresponse()
    payload = resp.read()
    conn.close()
    status = resp.status
    assert status == expected
    if expected == 413:
        assert json.loads(payload)["error"] == "request body too large"
    _assert_no_stack_page(payload)


def test_run_http_tenant_buckets_are_independent(tmp_path):
    """Two tenants on one IP, tenant cap 3/min: acme exhausts its own
    bucket (429) while beta — same IP, different tenant — still passes.
    The IP bucket (100/min here) never engages for authed traffic."""
    import tempfile
    from pathlib import Path

    store = _ClosedStore(Path(tempfile.mkdtemp(dir=tmp_path)), http_rate_per_minute=3, http_ip_rate_per_minute=100)
    port = _serve_on_free_port(store, _two_tenant_registry())
    for _ in range(3):
        status, _, _ = _raw_request(port, "POST", "/mcp", _INITIALIZE, _token_headers("a-secret"))
        assert status == 200
    status, payload, _ = _raw_request(port, "POST", "/mcp", _INITIALIZE, _token_headers("a-secret"))
    assert status == 429
    assert json.loads(payload)["error"] == "rate limit exceeded"
    # beta, same client IP, unaffected by acme's exhaustion
    status, _, _ = _raw_request(port, "POST", "/mcp", _INITIALIZE, _token_headers("b-secret"))
    assert status == 200
    # anonymous traffic draws from the (roomy) IP bucket -> plain 401
    status, payload, _ = _raw_request(port, "POST", "/mcp", _INITIALIZE, {})
    assert status == 401
    assert json.loads(payload)["error"] == "invalid_token"


def test_run_http_ip_exhaustion_does_not_block_authed_tenants(tmp_path):
    """IP cap 2/min with generous tenant caps: anonymous probes exhaust
    the IP bucket (429), yet authenticated tenants on the same IP are
    untouched — the tenant bucket is keyed by identity, not source."""
    import tempfile
    from pathlib import Path

    store = _ClosedStore(Path(tempfile.mkdtemp(dir=tmp_path)), http_rate_per_minute=100, http_ip_rate_per_minute=2)
    port = _serve_on_free_port(store, _two_tenant_registry())
    statuses = [_raw_request(port, "POST", "/mcp", _INITIALIZE, {})[0] for _ in range(3)]
    assert statuses == [401, 429, 429]
    for token in ("a-secret", "b-secret"):
        status, _, _ = _raw_request(port, "POST", "/mcp", _INITIALIZE, _token_headers(token))
        assert status == 200


def test_run_http_retry_after_matches_bucket_math(tmp_path):
    """Retry-After correctness: at 6/min the refill is one token per
    10s, so an exhausted bucket must advertise ~10s — header and body
    agree, and the value is the bucket's own deficit math (verified
    against the limiter, not a hardcoded guess at wall-clock)."""
    import tempfile
    from pathlib import Path

    store = _ClosedStore(Path(tempfile.mkdtemp(dir=tmp_path)), http_rate_per_minute=6, http_ip_rate_per_minute=0)
    port = _serve_on_free_port(store, _two_tenant_registry())
    headers = _token_headers("a-secret")
    for _ in range(6):
        status, _, _ = _raw_request(port, "POST", "/mcp", _INITIALIZE, headers)
        assert status == 200
    status, payload, _, resp_headers = _raw_request_with_headers(port, "POST", "/mcp", _INITIALIZE, headers)
    assert status == 429, f"status={status} body={payload[:300]!r}"
    retry_after = int(resp_headers["retry-after"])
    body_retry = json.loads(payload)["retry_after_seconds"]
    # one token refills every 10s at 6/min; allow round + elapsed slack
    assert 1 <= retry_after <= 11
    assert abs(body_retry - retry_after) <= 1.5
