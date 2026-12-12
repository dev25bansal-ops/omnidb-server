"""Tick boundary pass for omnidb_server/llm.py (resolve_llm_config + probe).

The config layer validates llm_base_url on the Config.load path
(_validate_llm_base_url, SEC-A3-05: https everywhere, http only on a
loopback literal), but direct Config(...) construction -- which is how
make_store and programmatic embedders build configs -- skips that
validator, and llm.resolve_llm_config passed hostile shapes straight
through to consolidate.py's outbound POST (Authorization header +
episode transcript). The resolver is the last gate before that POST,
so it now applies the same policy: a present-but-invalid base or
model is a typed ConfigError naming the field, never a silent
degradation or a passthrough.

Contract pinned here:
- absent (None / "") / whitespace-only base or model -> unset (None):
  autodetect probes the default endpoint, autodetect-off means the
  offline stub. Blank is "not configured", never "configured blank".
- present base must satisfy the config layer's URL policy (https, or
  http on a loopback literal; no schemeless / other-scheme /
  unparseable / control-character URLs), enforced here via
  _validate_llm_base_url so the two layers can never drift apart.
- present model must be a str with non-whitespace content.
- non-str / bool values in either field -> ConfigError naming the
  field (Config construction already refuses these; the resolver
  re-checks so duck-typed configs cannot smuggle them through).
- partial config (base without model or model without base) with
  autodetect OFF is returned as-is (documented passthrough: the
  caller treats a partial pair as unconfigured and runs the stub --
  consolidation degrades loudly enough via llm_used=false). With
  autodetect ON the missing half triggers one probe; a failed probe
  still degrades to (None, None) -- best-effort by design and pinned
  by test_llm_resolve.
- padded values are stripped at this boundary ("  m  " -> "m"), so
  downstream never posts to a space-padded URL or a padded model id.
- probe() ids must be strings with content: a non-str or blank id
  from a hostile/broken listing is skipped, never returned.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import omnidb_server.llm as llm_mod
from omnidb_server.config import Config, ConfigError
from omnidb_server.llm import probe, resolve_llm_config


def _cfg(**kwargs):
    return Config(home=".", **kwargs)


def _models_response(payload):
    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return payload

    return R()


def _probe_ok(monkeypatch, ids=("found",)):
    monkeypatch.setattr(
        llm_mod.httpx, "get",
        lambda url, **kw: _models_response({"data": [{"id": i} for i in ids]}),
    )


def _probe_refused(monkeypatch):
    def refused(url, **kwargs):
        raise ConnectionError("connection refused")

    monkeypatch.setattr(llm_mod.httpx, "get", refused)


# --- absent means unset; blank means unset (never "configured blank") ---------

@pytest.mark.parametrize("blank", ["", "   ", "\t\n"])
def test_blank_base_is_unset_autodetect_off(blank):
    assert resolve_llm_config(_cfg(llm_base_url=blank)) == (None, None)


def test_blank_model_is_unset_autodetect_off():
    assert resolve_llm_config(_cfg(llm_base_url="http://b/v1", llm_model="   ")) == (
        "http://b/v1", None)


def test_blank_base_autodetect_on_probes_default(monkeypatch):
    _probe_ok(monkeypatch)
    assert resolve_llm_config(_cfg(llm_base_url="   ", ollama_autodetect=True)) == (
        "http://127.0.0.1:11434/v1", "found")


def test_none_pair_autodetect_off_clean():
    assert resolve_llm_config(_cfg()) == (None, None)
    assert resolve_llm_config(_cfg(llm_base_url=None, llm_model=None)) == (None, None)


# --- present-but-invalid base refuses typed, naming llm_base_url --------------

@pytest.mark.parametrize("bad", [
    "b/v1",                             # schemeless
    "example.com/v1",
    "//example.com/v1",                 # protocol-relative
    "ftp://x/v1",                       # other scheme
    "file:///etc/passwd",
    "ws://x/v1",
    "http://api.example.com/v1",        # cleartext to a remote host (SEC-A3-05)
    "http://169.254.169.254/latest",    # metadata endpoint, plaintext
    "http://127.0.0.1@evil.com/v1",     # userinfo trick
    "http://[::1/v1",                   # unparseable
    "http://127.0.0.1/v1\nx",           # control character
    "https://api.example.com/v1\n",     # trailing newline
    "http://127.0.0.1/v1 x",            # embedded space
])
def test_invalid_base_refused_typed(bad):
    with pytest.raises(ConfigError, match="llm_base_url"):
        resolve_llm_config(_cfg(llm_base_url=bad, llm_model="m"))


@pytest.mark.parametrize("bad,on", [
    ("b/v1", True),
    ("http://api.example.com/v1", True),
    ("ftp://x/v1", False),
])
def test_invalid_base_refused_regardless_of_autodetect(bad, on):
    with pytest.raises(ConfigError, match="llm_base_url"):
        resolve_llm_config(_cfg(llm_base_url=bad, llm_model="m",
                                  ollama_autodetect=on))


# --- non-str values refused at the resolver (duck-typed configs) --------------

@pytest.mark.parametrize("bad", [42, True, 7.5, ["http://b/v1"], {"url": "x"}])
def test_non_str_base_refused_typed(bad):
    cfg = SimpleNamespace(llm_base_url=bad, llm_model="m", ollama_autodetect=False)
    with pytest.raises(ConfigError, match="llm_base_url"):
        resolve_llm_config(cfg)


@pytest.mark.parametrize("bad", [7, True, 1.5, ["m"]])
def test_non_str_model_refused_typed(bad):
    cfg = SimpleNamespace(llm_base_url="http://b/v1", llm_model=bad,
                          ollama_autodetect=False)
    with pytest.raises(ConfigError, match="llm_model"):
        resolve_llm_config(cfg)


def test_config_construction_refuses_non_str_fields():
    # Config's own type gate (unchanged by this pass): bool/int/list in a
    # str|None field is a ConfigError at construction, before resolve.
    for kwargs in ({"llm_base_url": True}, {"llm_base_url": 42},
                   {"llm_model": 7}, {"llm_api_key": 7},
                   {"ollama_autodetect": "yes"}):
        with pytest.raises(ConfigError):
            _cfg(**kwargs)


# --- valid shapes normalize and pass -------------------------------------------

def test_valid_https_and_loopback_pass():
    assert resolve_llm_config(_cfg(llm_base_url="https://api.example.com/v1",
                                   llm_model="m")) == (
        "https://api.example.com/v1", "m")
    assert resolve_llm_config(_cfg(llm_base_url="http://127.0.0.1:11434/v1",
                                   llm_model="m")) == (
        "http://127.0.0.1:11434/v1", "m")


def test_padded_values_stripped():
    assert resolve_llm_config(_cfg(llm_base_url="  https://api.example.com/v1  ",
                                   llm_model="  m  ")) == (
        "https://api.example.com/v1", "m")


def test_trailing_slashes_preserved_for_caller_strip():
    # consolidate/probe strip trailing slashes when joining paths; the
    # resolver returns the URL policy-validated, otherwise untouched.
    assert resolve_llm_config(_cfg(llm_base_url="https://api.example.com/v1///",
                                   llm_model="m")) == (
        "https://api.example.com/v1///", "m")


def test_partial_pair_autodetect_off_passthrough():
    # Documented passthrough (test_llm_resolve pins it too): a partial
    # pair is returned as-is; consolidate treats partial as unconfigured
    # and runs the offline stub with llm_used=false.
    assert resolve_llm_config(_cfg(llm_base_url="http://b/v1")) == ("http://b/v1", None)
    assert resolve_llm_config(_cfg(llm_model="m")) == (None, "m")


def test_partial_pair_autodetect_on_probes(monkeypatch):
    _probe_ok(monkeypatch)
    assert resolve_llm_config(_cfg(llm_base_url="http://b/v1",
                                   ollama_autodetect=True)) == (
        "http://b/v1", "found")
    assert resolve_llm_config(_cfg(llm_model="m", ollama_autodetect=True)) == (
        "http://127.0.0.1:11434/v1", "m")


def test_partial_pair_autodetect_probe_failure_degrades(monkeypatch):
    _probe_refused(monkeypatch)
    assert resolve_llm_config(_cfg(llm_base_url="http://b/v1",
                                   ollama_autodetect=True)) == (None, None)
    assert resolve_llm_config(_cfg(llm_model="m", ollama_autodetect=True)) == (None, None)


def test_absurdly_long_values_are_defined():
    # No length cap is imposed by either layer today; a 5k-char URL and
    # model resolve verbatim (httpx will fail the round-trip and the
    # consolidation chunk error path reports it). Pinned as defined,
    # so a future cap is a deliberate contract change.
    long_url = "https://x/" + "a" * 5000
    long_model = "m" * 5000
    assert resolve_llm_config(_cfg(llm_base_url=long_url, llm_model=long_model)) == (
        long_url, long_model)


# --- probe() listing hygiene ----------------------------------------------------

@pytest.mark.parametrize("payload,expected", [
    ({"data": [{"id": 7}, {"id": "ok"}]}, ["ok"]),
    ({"data": [{"id": True}]}, None),
    ({"data": [{"id": "  "}, {"id": "ok"}]}, ["ok"]),
    ({"data": [{"id": ""}]}, None),
])
def test_probe_skips_non_string_or_blank_ids(monkeypatch, payload, expected):
    monkeypatch.setattr(llm_mod.httpx, "get",
                        lambda url, **kw: _models_response(payload))
    assert probe("http://b/v1") == expected


@pytest.mark.parametrize("bad_base", [123, None])
def test_probe_non_str_base_returns_none(bad_base):
    assert probe(bad_base) is None


def test_probe_blank_base_never_raises(monkeypatch):
    _probe_refused(monkeypatch)
    assert probe("   ") is None
    assert resolve_llm_config(_cfg(ollama_autodetect=True)) == (None, None)


# --- downstream seam: consolidation refuses typed, never posts hostile ---------

def test_consolidation_refuses_schemeless_base_typed(tmp_path, monkeypatch):
    from conftest import make_store

    import omnidb_server.consolidate as consolidate

    posts = []

    def fake_post(url, json=None, headers=None, timeout=None):
        posts.append(url)
        raise AssertionError("must never POST to a refused endpoint")

    monkeypatch.setattr(consolidate.httpx, "post", fake_post)
    st = make_store(tmp_path, llm_base_url="b/v1", llm_model="m")
    for i in range(3):
        st.remember(f"episode {i}: user prefers dark mode", kind="episodic")
    with pytest.raises(ConfigError, match="llm_base_url"):
        consolidate.run_consolidation(st, hours=24)
    assert posts == []
    st.close()


def test_consolidation_refuses_cleartext_remote_typed(tmp_path, monkeypatch):
    from conftest import make_store

    import omnidb_server.consolidate as consolidate

    posts = []

    def fake_post(url, json=None, headers=None, timeout=None):
        posts.append(url)
        raise AssertionError("must never POST credentials in cleartext")

    monkeypatch.setattr(consolidate.httpx, "post", fake_post)
    st = make_store(tmp_path, llm_base_url="http://api.example.com/v1",
                    llm_model="m", llm_api_key="secret")
    for i in range(3):
        st.remember(f"episode {i}: user prefers dark mode", kind="episodic")
    with pytest.raises(ConfigError, match="llm_base_url"):
        consolidate.run_consolidation(st, hours=24)
    assert posts == []
    st.close()
