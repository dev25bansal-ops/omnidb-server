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


@pytest.fixture()
def live_http(tmp_path):
    """Run the real guarded listener on an ephemeral port; yield the port."""
    port = _free_port()
    store = _StoreStub(tmp_path)
    failures: list[BaseException] = []

    def serve():
        try:
            run_http(store, _registry(), host="127.0.0.1", port=port)
        except BaseException as exc:  # surfaced below, not swallowed in-thread
            failures.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()

    # uvicorn binds asynchronously; wait until the port accepts a connection
    # (or the serving thread dies, in which case fail with its exception).
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        if failures:
            raise AssertionError(f"run_http thread died: {failures[0]!r}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.25):
                break
        except OSError:
            time.sleep(0.05)
    else:
        raise AssertionError("run_http did not start listening within 15s")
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
    big = b"x" * (2 * 1024 * 1024)  # default cap is 1 MiB
    status, payload = _post(live_http, big, token="acme-secret")
    assert status == 413
    assert json.loads(payload)["error"] == "request body too large"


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
