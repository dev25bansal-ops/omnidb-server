"""Request guards for the streamable-HTTP listener (serve-http hardening).

`run_http` previously handed FastMCP's ASGI app straight to uvicorn: auth was
enforced (per-tenant bearer tokens, fail-closed), but nothing bounded a
request's *size* or *rate*. On a network listener that is a real exposure —
one tenant with a valid key (or one unauthenticated client hammering the
auth path itself) could stream an unbounded body into the JSON-RPC parser or
flood tool dispatch, and because the store serialises writers, slow tool
calls head-of-line block every other tenant.

`HttpGuard` is a pure-ASGI middleware (no Starlette dependency at the seam:
it wraps any ASGI app) enforcing, in order:

1. **Body-size cap** — `Content-Length` over `max_body_bytes` → 413 before
   the body is read; a counted streaming read that crosses the cap mid-body
   aborts with 413 as well (chunked uploads carry no honest length).
2. **Per-tenant rate limit** — a token bucket keyed by the resolved tenant
   (read from the `Authorization` bearer token via the registry — the same
   resolution `TenantTokenVerifier` performs, so the bucket identity *is*
   the auth identity). Exhausted → 429 with `Retry-After`.
3. **Per-client-IP rate limit for everything else** — unauthenticated or
   unresolvable requests draw from a per-IP bucket, so the auth path itself
   cannot be flooded cheaply. Exhausted → 429.

Buckets are in-process (one listener process — the home lock already
serialises writers to a single process, so a shared-store limit would add
nothing). Limits and the body cap are `Config` fields
(`http_max_body_bytes`, `http_rate_per_minute`, `http_ip_rate_per_minute`);
`0` disables a limiter, never the body cap's *existence* — set the cap to a
huge number instead.

The guard sits *outside* the MCP app but *inside* authentication semantics:
it never grants access (a request it passes still faces the token verifier),
and a 429/413 reveals nothing about credential validity beyond what an
unauthenticated probe already learns.
"""

from __future__ import annotations

import time
from typing import Any, Awaitable, Callable

from .tenancy import TenantError, TenantRegistry

# Token-bucket geometry: capacity is one minute's budget (so a legitimate
# burst of a minute's worth of calls is never throttled), refilled smoothly.
_BURST_SECONDS = 60.0


class _Bucket:
    __slots__ = ("tokens", "updated")

    def __init__(self, capacity: float, now: float) -> None:
        self.tokens = capacity
        self.updated = now


class RateLimiter:
    """Smooth token buckets keyed by an arbitrary string.

    One bucket per key; capacity = `per_minute`, refilled at
    `per_minute / 60` tokens per second. `per_minute <= 0` disables limiting
    entirely (every call allowed). Thread-safe enough for an async listener:
    buckets are only touched from the event loop, and the refill math is
    idempotent under interleaving.
    """

    def __init__(self, per_minute: float) -> None:
        self.per_minute = float(per_minute)
        self._buckets: dict[str, _Bucket] = {}

    def allow(self, key: str, now: float | None = None) -> tuple[bool, float]:
        """Take one token for `key`. Returns (allowed, retry_after_seconds)."""
        if self.per_minute <= 0:
            return True, 0.0
        now = time.monotonic() if now is None else now
        bucket = self._buckets.get(key)
        if bucket is None:
            bucket = _Bucket(self.per_minute, now)
            self._buckets[key] = bucket
        elapsed = max(0.0, now - bucket.updated)
        refill = elapsed * (self.per_minute / _BURST_SECONDS)
        bucket.tokens = min(self.per_minute, bucket.tokens + refill)
        bucket.updated = now
        if bucket.tokens >= 1.0:
            bucket.tokens -= 1.0
            return True, 0.0
        deficit = 1.0 - bucket.tokens
        retry_after = deficit / (self.per_minute / _BURST_SECONDS)
        return False, retry_after


def _bearer_token(headers: dict[str, str]) -> str | None:
    auth = headers.get("authorization")
    if not auth:
        return None
    parts = auth.split(None, 1)
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip() or None
    return None


def _client_ip(scope: dict) -> str:
    client = scope.get("client")
    if client:
        return str(client[0])
    return "unknown"


async def _send_json(
    send: Callable[[dict], Awaitable[None]],
    status: int,
    payload: dict,
    extra_headers: list[tuple[str, str]] | None = None,
) -> None:
    import json as _json

    body = _json.dumps(payload).encode("utf-8")
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode("ascii"))]
    for name, value in extra_headers or []:
        headers.append((name.encode("latin-1"), value.encode("latin-1")))
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


class HttpGuard:
    """ASGI middleware: body-size cap + per-tenant/IP rate limits.

    Identity for the tenant bucket is resolved through the same
    `TenantRegistry` the token verifier uses, so guard and auth can never
    disagree about who a key belongs to. Unresolvable tokens fall through to
    the IP bucket and then to the verifier, which rejects them with 401 —
    the guard adds limits, it does not add an auth path.
    """

    def __init__(
        self, app: Any, registry: TenantRegistry, *, max_body_bytes: int, tenant_per_minute: float, ip_per_minute: float
    ) -> None:
        self.app = app
        self.registry = registry
        self.max_body_bytes = int(max_body_bytes)
        self.tenant_limiter = RateLimiter(tenant_per_minute)
        self.ip_limiter = RateLimiter(ip_per_minute)

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}

        # 1. Declared-size cap: reject before reading a single byte.
        declared = headers.get("content-length")
        if declared is not None:
            try:
                declared_len = int(declared)
            except ValueError:
                declared_len = -1
            if declared_len > self.max_body_bytes or declared_len < 0:
                await _send_json(
                    send,
                    413,
                    {
                        "error": "request body too large",
                        "max_body_bytes": self.max_body_bytes,
                    },
                )
                return

        # 2/3. Rate limit: tenant bucket when the token resolves, else IP.
        token = _bearer_token(headers)
        tenant: str | None = None
        if token is not None:
            try:
                tenant = self.registry.resolve(token)
            except TenantError:
                tenant = None
        if tenant is not None:
            allowed, retry_after = self.tenant_limiter.allow(f"tenant:{tenant}")
        else:
            allowed, retry_after = self.ip_limiter.allow(f"ip:{_client_ip(scope)}")
        if not allowed:
            await _send_json(
                send,
                429,
                {
                    "error": "rate limit exceeded",
                    "retry_after_seconds": round(retry_after, 3),
                },
                extra_headers=[("Retry-After", str(max(1, round(retry_after))))],
            )
            return

        # Streaming cap: count body bytes as they arrive (chunked uploads
        # have no Content-Length to pre-check above). The moment the cap is
        # crossed we answer 413 ourselves and swallow the app's response --
        # rewriting a response the app already started would corrupt the
        # exchange, and the app must not see a truncated body either, so
        # further receives hand it an empty terminal message.
        #
        # "Already started" matters (tick 51): an app that sends
        # http.response.start before draining the body (a streaming
        # responder) has committed the status line. Emitting our 413 after
        # it would put a SECOND response.start on the wire — an ASGI
        # protocol violation the client reads as a corrupt/truncated 200.
        # So when the app started first, its response stands and ours is
        # suppressed; the cap still protected memory (the app never saw
        # the overflow bytes). FastMCP's read-first shape never hits this
        # branch, which is why tick 45's audit did not see it.
        seen = 0
        cap = self.max_body_bytes
        answered = False
        response_started = False

        async def counting_receive() -> dict:
            nonlocal seen, answered
            if answered:
                return {"type": "http.request", "body": b"", "more_body": False}
            message = await receive()
            if message.get("type") == "http.request":
                seen += len(message.get("body", b""))
                if seen > cap:
                    answered = True
                    message = dict(message)
                    message["body"] = b""
                    message["more_body"] = False
            return message

        async def guarding_send(message: dict) -> None:
            nonlocal response_started
            if answered:
                return  # the 413 below is the only response the client sees
            if message.get("type") == "http.response.start":
                # Only a start that reaches the client commits the status
                # line. A start sent after `answered` is swallowed above
                # and must NOT latch this — the read-first app does exactly
                # that (its start arrives post-overflow, into the swallow),
                # and the guard's own 413 is still owed in that shape.
                response_started = True
            await send(message)

        await self.app(scope, counting_receive, guarding_send)
        if answered and not response_started:
            await _send_json(
                send,
                413,
                {
                    "error": "request body too large",
                    "max_body_bytes": cap,
                },
            )
