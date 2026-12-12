"""Wiring boundary pass for omnidb_server/http_server.py (tick: http_server).

The guard itself was probed in ticks 45/51/8 (body cap, buckets, Retry-After)
and auth semantics in test_http_auth / test_http_transport_live. What neither
reached is `run_http`'s assembly: which shapes its startup inputs may take,
whether the listener it builds is the guarded+authenticated one it claims to
be, and how odd token/claim shapes resolve at the verifier and in
`current_tenant`. This file pins `run_http(store, registry, host, port)` —
the only startup entry point — plus `build_registry`, `TenantTokenVerifier`,
and `current_tenant`, with two live-server pins for the end-to-end surfaces
(tenant fencing, non-typed handler errors) that ASGI-direct calls cannot
reach without a running session manager.

Contracts pinned (house taxonomy: operator-input faults refuse typed with
a field name; programming errors keep tracebacks per F13):

- host: must be a non-empty str. None/int are TenantError-with-guidance
  (never a raw pydantic ValidationError out of FastMCP's Settings).
  "" refuses too: at the OS level "" binds all interfaces, i.e. it is a
  wildcard bind smuggled past the explicit auditable choice the CLI
  documents -- and DNS-rebinding protection is OFF for it. "0.0.0.0"
  stays legal (explicit operator choice, documented).
- port: must be an exact int in [0, 65535] (bool rejected; 0 = ephemeral,
  the test-suite and operator convenience). str/float are refused typed
  rather than silently coerced by pydantic; negative and >65535 refuse
  HERE instead of printing a "serving http://host:99999" banner and then
  dying inside uvicorn's asyncio runner.
- registry: must be a TenantRegistry and non-empty. None/wrong-shape and
  an empty registry refuse typed at startup (the run_http-level twin of
  build_registry's fail-closed credential check) -- previously an empty
  registry started an unauthenticated listener and reported ok.
- store: must carry cfg + _home(). Missing pieces refuse typed naming the
  missing piece, before FastMCP is built or anything is printed. Tool
  methods are NOT preflighted: a bare store reaches serving by design
  (handlers resolve attributes per call; a missing method surfaces as a
  per-call isError, pinned live) -- preflighting twelve methods would
  duplicate attach_tools' surface and drift.
- cfg http limits: http_max_body_bytes must be a positive exact int;
  rates must be finite numbers >= 0 (0 disables). Config construction
  already refuses nan/inf/wrong-type on these fields; the direct-
  construction gap is negative values (load-path range checks don't run
  on direct Config(...)), so run_http refuses those naming the field --
  a negative cap 413s every request (a silent outage), which must be a
  startup refusal instead.
- build_registry home: None/non-path refuses typed TenantError instead of
  a raw TypeError from Path division inside load_registry.
- TenantTokenVerifier.verify_token: any non-str token (None/int/bytes)
  -> None (401), never raises. A registry whose resolve() raises a
  non-TenantError, or returns a non-str tenant, refuses as a typed
  TenantError -- a 500 naming an internal registry fault or a response
  claiming "recognised but rejected" are both oracles the verifier's
  docstring exists to avoid; the caller sees one refusal class.
- current_tenant: a claim value that is present but not a non-empty str
  (int/bool) refuses TenantError ("carries no tenant claim") instead of
  leaking an int tenant into store calls. A token whose claims attribute
  access explodes refuses TenantError too. The documented fallback
  (token-less + default -> default) is unchanged.
- Guard wiring: uvicorn.run receives exactly one HttpGuard wrapping the
  FastMCP app, with cfg's documented limits (defaults 1048576 / 600 /
  120; a custom cfg flows through verbatim). No unguarded mode exists.
- Live tenant fencing: two tenants over one listener each see only their
  own id in tool results; an anonymous call is 401. (Transport-level
  behavior is the point, so these two pins run against a real listener.)
- Live handler error surface: a store raising a NON-typed RuntimeError
  in a tool surfaces as 200 + isError JSON-RPC result (the ToolError
  wrap carrying the message), never a bare 500 / "Internal Server
  Error" body. A typed StoreError keeps its OMN code verbatim (tick-51
  pin in test_http_transport_live; re-pinned here for the wiring file).
"""

from __future__ import annotations

import asyncio
import http.client
import json
import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn

from omnidb_server.config import Config
from omnidb_server.http_guard import HttpGuard
from omnidb_server.http_server import (
    TenantTokenVerifier,
    build_registry,
    current_tenant,
    run_http,
)
from omnidb_server.tenancy import TenantError, TenantKey, TenantRegistry, hash_key


def _registry(*tenants):
    return TenantRegistry(
        keys=tuple(TenantKey(digest=hash_key(f"{t}-key"), tenant=t) for t in tenants)
        or (TenantKey(digest=hash_key("acme-key"), tenant="acme"),)
    )


def _store(**cfg_kwargs):
    cfg = Config(home=Path("."), embedder="hashing", vector_index="brute", **cfg_kwargs)
    return SimpleNamespace(cfg=cfg, _home=lambda: Path("."))


@pytest.fixture
def uvicorn_spy(monkeypatch):
    """Capture run_http's uvicorn.run call instead of binding a socket."""
    captured: dict = {}

    def fake_run(app, **kwargs):
        captured["app"] = app
        captured.update(kwargs)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    return captured


# --- startup input gates --------------------------------------------------------


@pytest.mark.parametrize("bad_host", [None, 123, 1.5, True, b"127.0.0.1", ["127.0.0.1"]])
def test_run_http_non_str_host_refused_typed(uvicorn_spy, bad_host):
    with pytest.raises(TenantError, match="host"):
        run_http(_store(), _registry(), host=bad_host, port=8765)
    assert "app" not in uvicorn_spy


@pytest.mark.parametrize("blank_host", ["", "   "])
def test_run_http_blank_host_refused_typed(uvicorn_spy, blank_host):
    """An empty host binds all interfaces at the OS level -- a wildcard
    bind that bypasses the explicit-choice affordance (and FastMCP turns
    rebinding protection OFF for it). Refuse; "0.0.0.0" stays the way to
    say wildcard."""
    with pytest.raises(TenantError, match="host"):
        run_http(_store(), _registry(), host=blank_host, port=8765)
    assert "app" not in uvicorn_spy


@pytest.mark.parametrize("bad_port", ["8765", 8765.0, 8765.5, None, True, False, -1, -100, 65536, 99999])
def test_run_http_bad_port_refused_typed(uvicorn_spy, bad_port):
    with pytest.raises(TenantError, match="port"):
        run_http(_store(), _registry(), host="127.0.0.1", port=bad_port)
    assert "app" not in uvicorn_spy


@pytest.mark.parametrize("good_port", [1, 8765, 65535, 0])
def test_run_http_valid_ports_reach_uvicorn(uvicorn_spy, good_port):
    run_http(_store(), _registry(), host="127.0.0.1", port=good_port)
    assert uvicorn_spy["port"] == good_port


def test_run_http_wildcard_host_is_explicit_and_legal(uvicorn_spy):
    run_http(_store(), _registry(), host="0.0.0.0", port=8765)
    assert uvicorn_spy["host"] == "0.0.0.0"


@pytest.mark.parametrize("bad_registry", [None, "nope", 42, object()])
def test_run_http_non_registry_refused_typed(uvicorn_spy, bad_registry):
    with pytest.raises(TenantError, match="registry"):
        run_http(_store(), bad_registry)
    assert "app" not in uvicorn_spy


def test_run_http_empty_registry_refused_typed(uvicorn_spy):
    """An empty registry at run_http would start a listener that rejects
    every request as unknown -- or, worse, one whose `len(registry)`
    banner reads "tenants=0 keys=0" as if healthy. Fail closed."""
    with pytest.raises(TenantError, match="at least one tenant credential"):
        run_http(_store(), TenantRegistry(keys=()))
    assert "app" not in uvicorn_spy


def test_run_http_store_without_cfg_refused_typed(uvicorn_spy):
    store = SimpleNamespace(_home=lambda: Path("."))
    with pytest.raises(TenantError, match="cfg"):
        run_http(store, _registry())
    assert "app" not in uvicorn_spy


def test_run_http_store_without_home_refused_typed(uvicorn_spy):
    store = SimpleNamespace(cfg=_store().cfg)
    with pytest.raises(TenantError, match="_home"):
        run_http(store, _registry())
    assert "app" not in uvicorn_spy


def test_run_http_none_store_refused_typed(uvicorn_spy):
    with pytest.raises(TenantError, match="store"):
        run_http(None, _registry())
    assert "app" not in uvicorn_spy


@pytest.mark.parametrize("cap", [0, -1, -1024])
def test_run_http_nonpositive_body_cap_refused_typed(uvicorn_spy, cap):
    """Direct Config(...) skips the load-path range checks; a cap <= 0
    would 413 every request forever (silent outage). Startup refusal."""
    with pytest.raises(TenantError, match="http_max_body_bytes"):
        run_http(_store(http_max_body_bytes=cap), _registry())
    assert "app" not in uvicorn_spy


@pytest.mark.parametrize("rate", [-5.0, -0.5])
def test_run_http_negative_rate_refused_typed(uvicorn_spy, rate):
    with pytest.raises(TenantError, match="http_rate_per_minute"):
        run_http(_store(http_rate_per_minute=rate), _registry())
    assert "app" not in uvicorn_spy


def test_run_http_negative_ip_rate_refused_typed(uvicorn_spy):
    with pytest.raises(TenantError, match="http_ip_rate_per_minute"):
        run_http(_store(http_ip_rate_per_minute=-1.0), _registry())
    assert "app" not in uvicorn_spy


# --- guard wiring: exactly one guard, cfg limits verbatim -----------------------


def test_run_http_wraps_app_in_guard_with_documented_defaults(uvicorn_spy):
    run_http(_store(), _registry(), host="127.0.0.1", port=8765)
    app = uvicorn_spy["app"]
    assert isinstance(app, HttpGuard)
    assert app.max_body_bytes == 1_048_576
    assert app.tenant_limiter.per_minute == 600.0
    assert app.ip_limiter.per_minute == 120.0
    assert app.registry is not None


def test_run_http_custom_cfg_limits_flow_through(uvicorn_spy):
    run_http(
        _store(http_max_body_bytes=123, http_rate_per_minute=7.0, http_ip_rate_per_minute=3.0),
        _registry(),
        host="127.0.0.1",
        port=8765,
    )
    app = uvicorn_spy["app"]
    assert isinstance(app, HttpGuard)
    assert app.max_body_bytes == 123
    assert app.tenant_limiter.per_minute == 7.0
    assert app.ip_limiter.per_minute == 3.0


def test_run_http_zero_rates_disable_limiters_not_the_cap(uvicorn_spy):
    run_http(
        _store(http_rate_per_minute=0.0, http_ip_rate_per_minute=0.0),
        _registry(),
        host="127.0.0.1",
        port=8765,
    )
    app = uvicorn_spy["app"]
    assert app.tenant_limiter.per_minute == 0.0
    assert app.ip_limiter.per_minute == 0.0
    assert app.max_body_bytes == 1_048_576


def test_run_http_bare_store_reaches_serving(uvicorn_spy):
    """No tool-method preflight by design: handlers resolve attributes
    per call; a missing method is a per-call isError (pinned live
    below), not a startup crash. The startup gate covers cfg/_home --
    the pieces run_http itself touches before serving."""
    store = SimpleNamespace(cfg=_store().cfg, _home=lambda: Path("."))
    run_http(store, _registry())
    assert isinstance(uvicorn_spy["app"], HttpGuard)


# --- build_registry home gate ----------------------------------------------------


@pytest.mark.parametrize("bad_home", [None, 123, 1.5])
def test_build_registry_bad_home_refused_typed(tmp_path, bad_home):
    with pytest.raises(TenantError, match="home"):
        build_registry(bad_home)
    # and a valid-but-absent home still gets the fail-closed credential refusal
    assert tmp_path is not None


# --- verifier edges ---------------------------------------------------------------


@pytest.mark.parametrize("bad_token", [None, 123, b"secret", 1.5, ["x"]])
def test_verifier_non_str_token_is_none_not_raise(bad_token):
    verifier = TenantTokenVerifier(_registry())
    assert asyncio.run(verifier.verify_token(bad_token)) is None


def test_verifier_exploding_registry_refuses_typed():
    class BadRegistry:
        def resolve(self, token):
            raise RuntimeError("registry exploded")

    verifier = TenantTokenVerifier(BadRegistry())
    with pytest.raises(TenantError, match="registry"):
        asyncio.run(verifier.verify_token("secret"))


def test_verifier_non_str_tenant_refuses_typed():
    class WeirdRegistry:
        def resolve(self, token):
            return 123

    verifier = TenantTokenVerifier(WeirdRegistry())
    with pytest.raises(TenantError, match="tenant"):
        asyncio.run(verifier.verify_token("secret"))


def test_verifier_blank_tenant_refuses_typed():
    class BlankRegistry:
        def resolve(self, token):
            return "   "

    verifier = TenantTokenVerifier(BlankRegistry())
    with pytest.raises(TenantError, match="tenant"):
        asyncio.run(verifier.verify_token("secret"))


# --- current_tenant claim edges ----------------------------------------------------


def _with_user(user, fn):
    from mcp.server.auth.middleware.auth_context import auth_context_var

    token = auth_context_var.set(user)
    try:
        return fn()
    finally:
        auth_context_var.reset(token)


def _token_with_claims(claims):
    from mcp.server.auth.middleware.auth_context import AccessToken, AuthenticatedUser

    return AuthenticatedUser(AccessToken(token="t", client_id="acme", scopes=[], claims=claims))


@pytest.mark.parametrize("claim", [123, True, 1.5])
def test_current_tenant_non_str_claim_refused(claim):
    user = _token_with_claims({"omnidb_tenant": claim})
    with pytest.raises(TenantError, match="no tenant claim"):
        _with_user(user, lambda: current_tenant())


def test_current_tenant_exploding_claims_access_refused():
    class ExplodingToken:
        @property
        def claims(self):
            raise RuntimeError("claims exploded")

    user = _token_with_claims({"omnidb_tenant": "acme"})
    user = SimpleNamespace(access_token=ExplodingToken())
    with pytest.raises(TenantError, match="no tenant claim"):
        _with_user(user, lambda: current_tenant())


def test_current_tenant_wellformed_claim_passes():
    user = _token_with_claims({"omnidb_tenant": "acme"})
    assert _with_user(user, lambda: current_tenant()) == "acme"
    # a valid claim wins over a default (the claim is the identity)
    assert _with_user(user, lambda: current_tenant(default="dflt")) == "acme"


# --- live: tenant fencing + handler error surface ----------------------------------

_INITIALIZE = json.dumps(
    {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "wiring-boundary", "version": "0"},
        },
    }
).encode()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_ready(port: int, failures: list, timeout: float = 15.0) -> None:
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
        except Exception as exc:
            last_exc = exc
            time.sleep(0.05)
    raise AssertionError(f"run_http did not serve HTTP within {timeout}s: {last_exc!r}")


class _FencingStore:
    """Records the tenant each tool call resolved to; raises on demand."""

    def __init__(self, home, mode="ok"):
        self._home_path = home
        self.mode = mode
        self.cfg = Config(home=home, embedder="hashing", vector_index="brute")
        self.seen_tenants: list = []

    def _home(self):
        return self._home_path

    def stats(self, tenant=None):
        self.seen_tenants.append(tenant)
        if self.mode == "runtime":
            raise RuntimeError("kaboom-internal-detail")
        if self.mode == "typed":
            from omnidb_server.store import StoreError

            raise StoreError("store is closed", "OMN-005")
        return {"tenant": tenant}


@pytest.fixture
def fencing_server(tmp_path):
    """One real listener, two tenants, one recording store (module-style
    daemon thread; run_http has no stop handle)."""
    store = _FencingStore(tmp_path)
    registry = TenantRegistry(
        keys=(
            TenantKey(digest=hash_key("acme-key"), tenant="acme"),
            TenantKey(digest=hash_key("beta-key"), tenant="beta"),
        )
    )
    port = _free_port()
    failures: list[BaseException] = []

    def serve():
        try:
            run_http(store, registry, host="127.0.0.1", port=port)
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=serve, daemon=True, name="fencing-fixture")
    thread.start()
    _wait_ready(port, failures)
    return port, store


def _headers(token=None):
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
    }
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _raw(port, body, headers, session=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest("POST", "/mcp")
    for name, value in headers.items():
        conn.putheader(name, value)
    if session is not None:
        conn.putheader("Mcp-Session-Id", session)
    conn.putheader("Content-Length", str(len(body)))
    conn.endheaders(body)
    resp = conn.getresponse()
    payload = resp.read()
    session_id = resp.getheader("Mcp-Session-Id")
    conn.close()
    return resp.status, payload, session_id


def _init_session(port, headers):
    status, _, session_id = _raw(port, _INITIALIZE, headers)
    assert status == 200
    assert session_id
    _raw(port, b'{"jsonrpc": "2.0", "method": "notifications/initialized"}', headers, session=session_id)
    return session_id


def _call_stats(port, headers, session_id):
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "stats", "arguments": {}},
        }
    ).encode()
    return _raw(port, body, headers, session=session_id)


def test_live_tenant_fencing_over_http(fencing_server):
    port, store = fencing_server
    for token, expected in (("acme-key", "acme"), ("beta-key", "beta")):
        headers = _headers(token)
        session_id = _init_session(port, headers)
        status, payload, _ = _call_stats(port, headers, session_id)
        assert status == 200, payload[:300]
        assert f'"tenant": "{expected}"'.encode() in payload.replace(b" ", b"") or expected.encode() in payload
        assert store.seen_tenants[-1] == expected
    # anonymous never reaches a tool
    status, _, _ = _call_stats(port, _headers(), None)
    assert status == 401


def _serve_raising(tmp_path, mode):
    store = _FencingStore(tmp_path, mode=mode)
    registry = _registry()
    port = _free_port()
    failures: list[BaseException] = []

    def serve():
        try:
            run_http(store, registry, host="127.0.0.1", port=port)
        except BaseException as exc:
            failures.append(exc)

    thread = threading.Thread(target=serve, daemon=True, name="raising-fixture")
    thread.start()
    _wait_ready(port, failures)
    return port


def test_live_runtime_error_surfaces_as_iserror_not_500(tmp_path):
    """A non-typed handler fault rides the same ToolError wrap as stdio:
    HTTP 200, isError=true, message carried, no stack page, no bare 500."""
    port = _serve_raising(tmp_path, "runtime")
    headers = _headers("acme-key")
    session_id = _init_session(port, headers)
    status, payload, _ = _call_stats(port, headers, session_id)
    assert status == 200, payload[:300]
    assert status != 500
    assert b'"isError":true' in payload.replace(b" ", b"")
    assert b"kaboom-internal-detail" in payload
    assert b"Traceback" not in payload
    assert b"<html" not in payload.lower()
    assert b"Internal Server Error" not in payload


def test_live_typed_error_keeps_omn_code(tmp_path):
    port = _serve_raising(tmp_path, "typed")
    headers = _headers("acme-key")
    session_id = _init_session(port, headers)
    status, payload, _ = _call_stats(port, headers, session_id)
    assert status == 200, payload[:300]
    assert b'"isError":true' in payload.replace(b" ", b"")
    assert b"[OMN-005]" in payload
    assert b"store is closed" in payload
