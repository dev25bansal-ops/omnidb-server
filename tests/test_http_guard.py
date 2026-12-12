"""serve-http hardening: HttpGuard body cap + rate limits (http_guard.py).

The guard is tested against a stub ASGI app: these tests pin the guard's own
contract (413/429 semantics, bucket identity, refill) without standing up a
real listener. Auth itself stays pinned by test_http_auth.py -- the guard
adds limits, never an auth path.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from omnidb_server.http_guard import HttpGuard, RateLimiter
from omnidb_server.tenancy import TenantKey, TenantRegistry, hash_key


def _registry() -> TenantRegistry:
    return TenantRegistry(keys=(
        TenantKey(digest=hash_key("acme-secret"), tenant="acme"),
        TenantKey(digest=hash_key("globex-secret"), tenant="globex"),
    ))


async def _ok_app(scope, receive, send):
    # drain the request body like a real JSON-RPC handler would
    body = b""
    while True:
        message = await receive()
        body += message.get("body", b"")
        if not message.get("more_body"):
            break
    payload = json.dumps({"echo_bytes": len(body)}).encode()
    await send({"type": "http.response.start", "status": 200, "headers": [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(payload)).encode())]})
    await send({"type": "http.response.body", "body": payload})


def _run(guard: HttpGuard, *, token=None, body=b"{}", chunks=None,
         client=("203.0.113.1", 5000), declared_length=None):
    """Drive one request through the guard; return (status, headers, body)."""
    headers = [(b"host", b"localhost")]
    if token is not None:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    if declared_length is not None:
        headers.append((b"content-length", str(declared_length).encode()))
    scope = {"type": "http", "method": "POST", "path": "/mcp",
             "headers": headers, "client": client}
    pieces = chunks if chunks is not None else [body]

    async def receive():
        if pieces:
            piece = pieces.pop(0)
            return {"type": "http.request", "body": piece,
                    "more_body": bool(pieces)}
        return {"type": "http.request", "body": b"", "more_body": False}

    sent: list[dict] = []

    async def send(message):
        sent.append(message)

    asyncio.run(guard(scope, receive, send))
    start = next(m for m in sent if m["type"] == "http.response.start")
    resp_headers = {k.decode().lower(): v.decode()
                    for k, v in start.get("headers", [])}
    resp_body = b"".join(m.get("body", b"") for m in sent
                         if m["type"] == "http.response.body")
    return start["status"], resp_headers, resp_body


def _guard(**overrides):
    kwargs = {"max_body_bytes": 1024, "tenant_per_minute": 3.0,
              "ip_per_minute": 2.0}
    kwargs.update(overrides)
    return HttpGuard(_ok_app, _registry(), **kwargs)


def test_under_limits_passes_through():
    status, _, body = _run(_guard(), token="acme-secret")
    assert status == 200
    assert json.loads(body)["echo_bytes"] == 2


def test_declared_oversize_body_rejected_before_read():
    guard = _guard()
    status, _, body = _run(guard, token="acme-secret", declared_length=2048)
    assert status == 413
    assert json.loads(body)["max_body_bytes"] == 1024


def test_streamed_oversize_body_rejected():
    chunks = [b"x" * 600, b"y" * 600]  # 1200 > 1024, no Content-Length given
    status, _, body = _run(_guard(), token="acme-secret", chunks=chunks)
    assert status == 413
    assert json.loads(body)["error"] == "request body too large"


def test_tenant_bucket_throttles_fourth_request():
    guard = _guard()  # tenant limit 3/min
    for _ in range(3):
        status, _, _ = _run(guard, token="acme-secret")
        assert status == 200
    status, headers, body = _run(guard, token="acme-secret")
    assert status == 429
    assert "retry-after" in headers
    assert json.loads(body)["error"] == "rate limit exceeded"
    # a different tenant has its own bucket and is unaffected
    status, _, _ = _run(guard, token="globex-secret")
    assert status == 200


def test_bad_token_draws_from_ip_bucket_not_tenant_bucket():
    guard = _guard()  # ip limit 2/min
    for _ in range(2):
        status, _, _ = _run(guard, token="not-a-key")
        assert status == 200  # passes guard; the real verifier would 401
    status, _, _ = _run(guard, token="not-a-key")
    assert status == 429
    # a different client IP is unaffected
    status, _, _ = _run(guard, token="not-a-key", client=("198.51.100.9", 5000))
    assert status == 200
    # and a valid tenant from the throttled IP still has its own bucket
    status, _, _ = _run(guard, token="acme-secret",
                        client=("203.0.113.1", 5000))
    assert status == 200


def test_zero_limits_disable_throttling():
    guard = _guard(tenant_per_minute=0.0, ip_per_minute=0.0)
    for _ in range(6):
        status, _, _ = _run(guard, token="acme-secret")
        assert status == 200


def test_non_http_scope_passes_through():
    async def probe_app(scope, receive, send):
        await send({"type": "lifespan.startup.complete"})

    guard = HttpGuard(probe_app, _registry(), max_body_bytes=10,
                      tenant_per_minute=1.0, ip_per_minute=1.0)
    sent = []

    async def send(message):
        sent.append(message)

    asyncio.run(guard({"type": "lifespan"}, lambda: None, send))
    assert sent == [{"type": "lifespan.startup.complete"}]


def test_rate_limiter_refills_smoothly():
    limiter = RateLimiter(per_minute=60.0)  # 1 token/second
    allowed, _ = limiter.allow("k", now=100.0)
    assert allowed
    # drain the remaining 59 instantly
    for _ in range(59):
        allowed, _ = limiter.allow("k", now=100.0)
        assert allowed
    allowed, retry_after = limiter.allow("k", now=100.0)
    assert not allowed
    assert 0.9 < retry_after <= 1.0
    # one second later exactly one token has refilled
    allowed, _ = limiter.allow("k", now=101.0)
    assert allowed
    allowed, _ = limiter.allow("k", now=101.0)
    assert not allowed


def test_rate_limiter_disabled_allows_everything():
    limiter = RateLimiter(per_minute=0.0)
    for _ in range(100):
        allowed, _ = limiter.allow("k", now=0.0)
        assert allowed


@pytest.mark.parametrize("env_name,env_value", [
    ("OMNIDB_HTTP_MAX_BODY_BYTES", "0"),
    ("OMNIDB_HTTP_RATE_PER_MINUTE", "-1"),
    ("OMNIDB_HTTP_IP_RATE_PER_MINUTE", "-0.5"),
])
def test_config_rejects_invalid_http_guard_values(tmp_path, monkeypatch,
                                                  env_name, env_value):
    # Validation lives on the load() path (config.py: _validate_config is
    # called from load_detailed, not __post_init__), so drive it through env.
    from omnidb_server.config import Config, ConfigError

    monkeypatch.setenv(env_name, env_value)
    with pytest.raises(ConfigError):
        Config.load(tmp_path)


# --- tick-51 re-sweep: response-started-before-overflow -------------------
# The streamed-cap path answers 413 itself once the counted body crosses
# the cap. If the wrapped app has ALREADY sent http.response.start (a
# streaming app that answers before draining the body), the guard must
# not emit a second response.start: ASGI forbids it, and on a real
# socket the client sees a corrupt exchange. Pinned against a stub app
# that starts its response mid-body; the read-first shape (FastMCP's
# actual pattern, and the shape above) already answers a clean 413.

async def _early_start_app(scope, receive, send):
    await receive()
    await send({"type": "http.response.start", "status": 200, "headers": []})
    await send({"type": "http.response.body", "body": b"partial",
                "more_body": True})
    await receive()  # crosses the cap inside the guard
    await send({"type": "http.response.body", "body": b"tail"})


def test_streamed_overflow_after_response_started_sends_one_response():
    guard = HttpGuard(_early_start_app, _registry(), max_body_bytes=150,
                      tenant_per_minute=0, ip_per_minute=0)
    pieces = [b"x" * 100, b"y" * 100]

    async def receive():
        if pieces:
            piece = pieces.pop(0)
            return {"type": "http.request", "body": piece,
                    "more_body": bool(pieces)}
        return {"type": "http.request", "body": b"", "more_body": False}

    sent: list[dict] = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "method": "POST", "path": "/mcp",
             "headers": [(b"host", b"localhost")],
             "client": ("203.0.113.1", 5000)}
    asyncio.run(guard(scope, receive, send))

    starts = [m for m in sent if m["type"] == "http.response.start"]
    assert len(starts) == 1, sent  # never a second response.start
    assert starts[0]["status"] == 200  # the app's own response stands
    body = b"".join(m.get("body", b"") for m in sent
                    if m["type"] == "http.response.body")
    assert b"request body too large" not in body  # no 413 spliced after
