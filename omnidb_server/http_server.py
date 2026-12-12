"""Streamable-HTTP transport with per-tenant bearer auth (ADR-08).

## Why this file exists

`create_mcp(store).run()` is stdio: one process, one pipe, one identity. A
tenant boundary needs per-*request* identity, which stdio cannot carry. This
module adds the HTTP transport and wires OmniDB's own credential check into
MCP's auth middleware.

## What the boundary actually is

The credential is verified **here**, by OmniDB, against a registry built from
the deployment's own config (`omnidb_server.tenancy`). The resolved tenant is
carried on the MCP access token and read back inside tool bodies.

**No tool takes a `tenant_id` argument.** That is the property that makes this a
boundary rather than a label: a caller cannot name its own tenant, because it
never supplies one.

## Fail-closed, at three levels

1. **Startup.** No keys configured → refuse to listen. A multi-tenant server
   with no credentials is an open server, and that is never intended.
2. **Per request.** Absent, malformed, or unknown bearer token → 401. There is
   no anonymous path and no default-tenant fallback.
3. **Per tool call.** A tool that cannot resolve a tenant raises rather than
   running unscoped.

## The lock is no longer a security boundary

`server.py:_acquire_home_lock` still serialises writers — that stays. But a
network listener means one process serves N tenants, so the lock guarantees
**ordering**, never **authorisation**. The audit's SEC-03 (ReDoS) is re-graded
from "self-inflicted" to a real cross-tenant DoS for exactly this reason.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import __version__
from .tenancy import TenantError, TenantRegistry, load_registry

# Where a resolved tenant is stashed on the MCP access token. A private claim
# name so it cannot collide with a standard OAuth claim.
_TENANT_CLAIM = "omnidb_tenant"


def _validate_startup(store, registry, host, port) -> None:
    """Refuse hostile startup inputs typed, before anything is built or
    printed (wiring boundary pass).

    `run_http` previously forwarded host/port straight into FastMCP's
    pydantic Settings (a raw ValidationError for None, silent coercion
    for "8765"/8765.0/True, and acceptance of -1/99999 -- which then
    printed a "serving http://host:99999" banner and died inside
    uvicorn's asyncio runner). An empty registry started a listener
    whose banner read "tenants=0 keys=0" as if healthy. And direct
    Config(...) construction skips the load-path range checks, so a
    non-positive body cap would 413 every request forever -- a silent
    outage that must be a startup refusal instead.

    Taxonomy: TenantError, the startup-refusal class `_cmd_serve_http`
    already surfaces (build_registry). Tool methods are deliberately
    NOT preflighted: handlers resolve attributes per call, so a bare
    store reaches serving and a missing method is a per-call isError --
    preflighting twelve methods would duplicate attach_tools' surface.
    """
    if not isinstance(host, str) or not host.strip():
        raise TenantError(
            "serve-http host must be a non-empty string (got "
            f"{host!r}); use 127.0.0.1 for loopback or 0.0.0.0 for an "
            "explicit wildcard bind"
        )
    if isinstance(port, bool) or not isinstance(port, int) or not 0 <= port <= 65535:
        raise TenantError(f"serve-http port must be an integer in [0, 65535] (got {port!r}); 0 means an ephemeral port")
    if not isinstance(registry, TenantRegistry):
        raise TenantError(f"serve-http registry must be a TenantRegistry (got {type(registry).__name__})")
    if len(registry) == 0:
        raise TenantError(
            "serve-http requires at least one tenant credential. Set `tenants` "
            "in omnidb.toml, write <home>/tenants.json, or run "
            "`omnidb-server tenant-key` to generate one. Refusing to start an "
            "unauthenticated multi-tenant listener."
        )
    if store is None or not hasattr(store, "_home"):
        raise TenantError("serve-http store must provide _home() (got a store without one)")
    if not hasattr(store, "cfg"):
        raise TenantError("serve-http store must carry cfg (got a store without one)")
    cfg = store.cfg
    cap = getattr(cfg, "http_max_body_bytes", None)
    if isinstance(cap, bool) or not isinstance(cap, int) or cap < 1:
        raise TenantError(f"config value http_max_body_bytes must be a positive integer (got {cap!r})")
    for name in ("http_rate_per_minute", "http_ip_rate_per_minute"):
        rate = getattr(cfg, name, None)
        if (
            isinstance(rate, bool)
            or not isinstance(rate, (int, float))
            or rate != rate
            or rate in (float("inf"), float("-inf"))
            or rate < 0
        ):
            raise TenantError(
                f"config value {name} must be a finite number >= 0 (got {rate!r}); 0 disables the limiter"
            )


def _mcp_access_token_type():
    """Import the AccessToken type lazily, with a clear error if unavailable.

    It ships with `mcp`, but importing at module scope would make stdio-only
    deployments depend on the HTTP stack being importable.
    """
    try:
        from mcp.server.auth.middleware.auth_context import AccessToken

        return AccessToken
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError(
            "the installed mcp build has no server auth support; serve-http needs it, stdio does not"
        ) from exc


class TenantTokenVerifier:
    """MCP `TokenVerifier` that resolves an OmniDB key to a tenant.

    The MCP framework hands us the raw `Authorization` header value; we do the
    lookup ourselves rather than delegating to an external introspection
    endpoint, so the credential check is auditable inside this repository.
    """

    def __init__(self, registry: TenantRegistry) -> None:
        self._registry = registry

    async def verify_token(self, token: str):
        """Return an `AccessToken` carrying the tenant, or None to reject.

        Returning None is the framework's "unauthenticated" signal and produces
        a 401. Raising would surface as a 500, which would tell an attacker
        that the token was *recognised but rejected* — a different oracle.

        Non-string tokens are simply unknown credentials -> None. A
        registry that explodes or resolves to a non-string/blank tenant
        is an internal wiring fault, not a credential verdict: it raises
        TenantError (the refusal class every other startup/identity
        failure here uses), so the failure is diagnosable as ours rather
        than leaking as a 500 or a pydantic ValidationError.
        """
        _AccessToken = _mcp_access_token_type()
        if not isinstance(token, str):
            return None
        try:
            tenant = self._registry.resolve(token)
        except TenantError:
            return None
        except Exception as exc:
            raise TenantError(f"tenant registry failed to resolve a credential: {exc}") from exc
        if not isinstance(tenant, str) or not tenant.strip():
            raise TenantError(f"tenant registry resolved a credential to an invalid tenant (got {tenant!r})")
        # expires_at=None: OmniDB keys do not expire on their own. Rotation is
        # the lifecycle. A fabricated far-future expiry would be a lie that
        # clients might cache against.
        # scopes=[]: no OAuth scopes are granted — a key grants whole-tenant
        # access, nothing finer, and an empty list is the honest rendering of
        # that.
        return _AccessToken(
            token=token,
            client_id=tenant,
            scopes=[],
            claims={_TENANT_CLAIM: tenant},
        )

    def describe(self) -> dict:
        return self._registry.describe()


def current_tenant(default: str | None = None) -> str:
    """The tenant for the in-flight request, or `default` outside HTTP.

    stdio tool calls have no access token, so they fall back to the
    single-tenant id. That keeps one code path in every tool body: they always
    receive a tenant, never "no tenant".
    """
    try:
        from mcp.server.auth.middleware.auth_context import get_access_token
    except ImportError:  # pragma: no cover - dependency guard
        if default is None:
            raise
        return default

    token = get_access_token()
    if token is None:
        if default is None:
            raise TenantError("no access token on this request")
        return default
    try:
        tenant = (getattr(token, "claims", None) or {}).get(_TENANT_CLAIM)
    except Exception:
        # A claims mapping that explodes on access is a broken token, not
        # an identity: refuse exactly like a claimless token.
        tenant = None
    if not isinstance(tenant, str) or not tenant.strip():
        # A token that authenticated but carries no usable tenant claim
        # (absent, blank, or a non-string smuggled by a foreign verifier)
        # means the verifier was bypassed or a different auth backend is
        # wired in. Either way this request has no tenant and must not
        # run unscoped -- and an int/bool claim must never leak downstream
        # as a "tenant".
        raise TenantError("access token carries no tenant claim")
    return tenant


def build_auth(registry: TenantRegistry) -> tuple:
    """Build the `(token_verifier, auth_settings)` pair FastMCP expects.

    `token_verifier` does the credential check; `auth` carries the resource
    server metadata. They are separate arguments — passing a backend where
    `AuthSettings` is expected is a silent no-op at runtime and would leave the
    listener unauthenticated, so the pairing is asserted by a test.

    `AuthSettings` is required even for a purely local credential check,
    because the MCP spec models a protected server as a resource server. The
    issuer URL is informational here — there is no external issuer — but a
    syntactically valid placeholder keeps clients from refusing to connect.
    """
    from mcp.server.auth.settings import AuthSettings
    from pydantic import AnyHttpUrl

    settings = AuthSettings(
        issuer_url=AnyHttpUrl("https://omnidb.invalid/local-keys"),
        resource_server_url=AnyHttpUrl("https://omnidb.invalid"),
        required_scopes=[],
    )
    return TenantTokenVerifier(registry), settings


def build_registry(home, config_tenants: dict | None = None) -> TenantRegistry:
    """Load the registry, refusing an empty one for a multi-tenant listener.

    Called only by `serve-http`. stdio uses `tenancy.single_tenant()` and is
    unaffected.
    """
    if not isinstance(home, (str, Path)):
        raise TenantError(
            f"serve-http home must be a path (got {type(home).__name__}); pass the configured home directory"
        )
    registry = load_registry(Path(home), config_tenants)
    if len(registry) == 0:
        raise TenantError(
            "serve-http requires at least one tenant credential. Set `tenants` "
            "in omnidb.toml, write <home>/tenants.json, or run "
            "`omnidb-server tenant-key` to generate one. Refusing to start an "
            "unauthenticated multi-tenant listener."
        )
    return registry


def run_http(
    store: Any,
    registry: TenantRegistry,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> None:
    """Serve `store` over streamable HTTP with per-tenant auth.

    Binds to loopback by default. A wildcard bind is a decision the operator
    makes explicitly, and the first thing to check when this is exposed.

    The ASGI app is wrapped in `HttpGuard` (body-size cap + per-tenant/IP
    rate limits from the store config) and served by uvicorn directly —
    mirroring `FastMCP.run_streamable_http_async` — because the SDK's
    `mcp.run()` offers no middleware seam, and an unguarded listener is an
    unbounded-body, unthrottled one.
    """
    _validate_startup(store, registry, host, port)

    from mcp.server.fastmcp import FastMCP

    token_verifier, auth_settings = build_auth(registry)
    mcp = FastMCP(
        "omnidb",
        host=host,
        port=port,
        token_verifier=token_verifier,
        auth=auth_settings,
    )
    # Same defect as the stdio transport: FastMCP's version fallback is the mcp
    # SDK's version, not ours (see `create_mcp`).
    mcp._mcp_server.version = __version__

    # Reuse the exact tool surface stdio exposes. Two hand-maintained copies of
    # ten tools would drift, and a drift here is a *security* drift: a tool
    # added to one and not the other is a tool with no tenant check.
    _register_tools(mcp, store)

    print(
        f"omnidb-server: serving http://{host}:{port} home={store._home()} "
        f"tenants={len(registry.tenants)} keys={len(registry)}",
        file=__import__("sys").stderr,
        flush=True,
    )

    from .http_guard import HttpGuard

    cfg = store.cfg
    guarded = HttpGuard(
        mcp.streamable_http_app(),
        registry,
        max_body_bytes=cfg.http_max_body_bytes,
        tenant_per_minute=cfg.http_rate_per_minute,
        ip_per_minute=cfg.http_ip_rate_per_minute,
    )

    import uvicorn

    uvicorn.run(
        guarded,
        host=mcp.settings.host,
        port=mcp.settings.port,
        log_level=mcp.settings.log_level.lower(),
    )


def _register_tools(mcp, store) -> None:
    """Register the shared tool surface.

    Imported here rather than at module scope to keep the HTTP path free of a
    circular import with `server.py`.
    """

    # current_tenant raises when the token is absent or carries no tenant claim.
    # Passing it is what makes this transport fail closed; the default resolver
    # in attach_tools is the stdio one, which has no token to check.
    from .server import attach_tools

    attach_tools(mcp, store, tenant_resolver=current_tenant)
