from __future__ import annotations

import httpx

from .config import ConfigError, _validate_llm_base_url

_OLLAMA_DEFAULT_BASE = "http://127.0.0.1:11434/v1"
_PROBE_TIMEOUT_S = 1.5


def probe(base_url: str) -> list[str] | None:
    """Model ids from an OpenAI-compatible {base}/models endpoint.

    Returns None on any connection/parse failure or when no usable models
    are listed. Never raises. A listing entry counts only when its id is a
    non-blank string -- a hostile or broken endpoint returning numeric or
    whitespace ids must not leak them into the resolved pair.
    """
    if not isinstance(base_url, str) or not base_url.strip():
        return None
    try:
        response = httpx.get(f"{base_url.strip().rstrip('/')}/models", timeout=_PROBE_TIMEOUT_S)
        response.raise_for_status()
        data = response.json().get("data") or []
        ids = [
            entry["id"]
            for entry in data
            if isinstance(entry, dict) and isinstance(entry.get("id"), str) and entry["id"].strip()
        ]
        return ids or None
    except Exception:
        return None


def _normalize_field(value: object, name: str) -> str | None:
    """One llm_* string field -> stripped str, None when unset, ConfigError
    when present but not a string. Empty/whitespace-only is unset, matching
    _env's treatment of blank config sources: blank means "not configured",
    never "configured blank".
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise ConfigError(f"config value {name} must be a string or None (got {type(value).__name__})")
    stripped = value.strip()
    return stripped or None


def _resolve_base_url(value: object) -> str | None:
    """Policy gate for a present base URL, mirroring Config.load's SEC-A3-05
    validator (applied here too, so direct Config(...) construction -- which
    skips _validate_config -- cannot smuggle a cleartext, schemeless, or
    unparseable endpoint into the outbound POST). Control characters and
    embedded spaces are refused on the RAW value (urlsplit tolerates them,
    httpx and HTTP headers do not); plain edge whitespace is then stripped
    by _normalize_field. Returns the stripped value when valid, None when
    unset.
    """
    if isinstance(value, str) and value.strip() and any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in value.strip(" ")):
        raise ConfigError(f"config value llm_base_url must not contain control characters or spaces (got {value!r})")
    normalized = _normalize_field(value, "llm_base_url")
    if normalized is None:
        return None
    _validate_llm_base_url(normalized)
    return normalized


def resolve_llm_config(cfg) -> tuple[str | None, str | None]:
    """Resolve (base_url, model) for consolidation.

    Explicit config wins. With ollama_autodetect on, probe the configured
    endpoint (or the Ollama default) once - 1.5s budget - and take the
    first listed model unless one is pinned. A failed probe yields
    (None, None) so consolidation runs the offline stub instead:
    autodetect is best-effort by design.

    A present-but-invalid explicit value is NOT a probe failure: it is a
    misconfiguration, refused with ConfigError naming the field (the
    config layer's taxonomy, matching _validate_llm_base_url and
    validate_selector). Silently degrading a schemeless or cleartext
    endpoint to the stub -- or worse, POSTing the Authorization header
    and episode transcript to it -- is exactly what the URL policy
    exists to prevent. Blank values are unset (see _normalize_field);
    a partial pair with autodetect off is returned as-is (the caller
    treats partial as unconfigured).
    """
    base_url = _resolve_base_url(cfg.llm_base_url)
    model = _normalize_field(cfg.llm_model, "llm_model")
    if (base_url and model) or not cfg.ollama_autodetect:
        return base_url, model
    endpoint = base_url or _OLLAMA_DEFAULT_BASE
    ids = probe(endpoint)
    if ids is None:
        return None, None
    return endpoint, model or ids[0]
