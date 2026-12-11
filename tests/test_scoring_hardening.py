"""Boundary-hardening pins for scoring.py and recall.py (tick 47 sweep).

Every function here is documented as total/dependency-free ("no exceptions
for any finite input") or as a hard fence, so the contract under test is:
wrong-type or non-finite inputs must never escape as raw
TypeError/ValueError/OverflowError, and a non-finite score must never be
returned silently — the module either rejects it with the store taxonomy or
the value is unreachable from production (config's finite gate, store's
exact-int gates), which the control pins below establish.

Defects pinned (failed before the fix):
- scoring.final_score / temporal_term: NaN/inf propagated into the score
  (``math.isfinite`` was never checked) and ``float()`` coercions leaked raw
  ValueError/TypeError/OverflowError for str/None/object/huge-int inputs;
  numeric strings were silently accepted as numbers.
- scoring.is_present_tense_query: non-str non-None input raised raw
  ``re`` TypeError (None already returned False).
- recall.run_recall: the ``k < 1`` guard compared raw values, so a str/None
  ``k`` raised raw TypeError and float/bool ``k`` silently coerced via
  ``int()`` — reachable through ``store.query(k=...)``, which passes ``k``
  unvalidated (``store.recall`` already gates it typed).

Controls pinned (passed before the fix, recorded so the reasoning is
reviewable): Decimal inputs are legitimate numbers and coerce; ``None``
query means "not present-tense"; a negative/zero weight short-circuits
``temporal_term`` before any coercion; config's finite gate rejects NaN/inf
weights at load *and* on direct construction (so scoring's finite guard is
defense-in-depth, not the load-bearing wall); ``store.recall`` rejects
non-str query and non-int ``k``/``k_fetch``/``as_of`` with OMN-002;
``recall._as_mapping`` tolerates every non-object metadata shape (audit
C11) and ``recall._compiled_pattern`` degrades a bad regex to ``None``.
"""

from __future__ import annotations

import math
from decimal import Decimal

import pytest
from conftest import make_store

from omnidb_server.config import Config, ConfigError
from omnidb_server.recall import _as_mapping, _compiled_pattern
from omnidb_server.scoring import (
    final_score,
    is_present_tense_query,
    temporal_term,
)
from omnidb_server.store import E_TYPE, StoreError

_BASE = dict(rrf=1.0, age_ms=0.0, access_count=1, half_life_ms=1000.0)


# ---------------------------------------------------------------------------
# scoring.final_score: non-finite must reject, never propagate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"rrf": float("nan")},
        {"rrf": float("inf")},
        {"rrf": float("-inf")},
        {"age_ms": float("nan")},
        {"age_ms": float("inf")},
        {"half_life_ms": float("nan")},
        {"half_life_ms": float("-inf")},
        {"recency_weight": float("nan")},
        {"recency_weight": float("inf")},
        {"freq_weight": float("inf")},
        {"access_count": float("nan")},
        {"access_count": float("inf")},
        {"access_count": 10**400},
        {"half_life_ms": 10**400},
    ],
    ids=[
        "rrf-nan",
        "rrf-inf",
        "rrf--inf",
        "age-nan",
        "age-inf",
        "half-life-nan",
        "half-life--inf",
        "recency-w-nan",
        "recency-w-inf",
        "freq-w-inf",
        "access-nan",
        "access-inf",
        "access-huge-int",
        "half-life-huge-int",
    ],
)
def test_final_score_rejects_non_finite_with_store_error(override):
    """NaN/inf used to flow straight into the returned score (silent
    corruption: a NaN score sorts unpredictably and round-trips through
    JSON as ``NaN``). The module now rejects with the store taxonomy."""
    with pytest.raises(StoreError) as raised:
        final_score(**{**_BASE, **override})
    assert raised.value.code == E_TYPE


@pytest.mark.parametrize(
    "override",
    [
        {"rrf": "1.5"},
        {"rrf": "not-a-number"},
        {"age_ms": "1000"},
        {"rrf": None},
        {"rrf": object()},
        {"access_count": "3"},
        {"half_life_ms": None},
        {"recency_weight": "0.2"},
        {"freq_weight": None},
    ],
    ids=[
        "rrf-num-str",
        "rrf-bad-str",
        "age-str",
        "rrf-none",
        "rrf-object",
        "access-str",
        "half-life-none",
        "recency-w-str",
        "freq-w-none",
    ],
)
def test_final_score_rejects_wrong_types_with_store_error(override):
    """``float()`` alone leaked raw ValueError/TypeError for str/None/
    object and silently accepted numeric strings. Now: StoreError OMN-002."""
    with pytest.raises(StoreError) as raised:
        final_score(**{**_BASE, **override})
    assert raised.value.code == E_TYPE


def test_final_score_accepts_decimal_numbers():
    """Control: Decimal is a legitimate real number (JSON-ish callers,
    money-adjacent pipelines). ``float()`` coercion keeps working."""
    score, recency, frequency = final_score(
        rrf=Decimal("1.5"), age_ms=Decimal("5"), access_count=1, half_life_ms=1000.0
    )
    assert math.isfinite(score)
    assert score == 1.5 + 0.15 * recency + 0.05 * frequency


@pytest.mark.parametrize(
    "override",
    [
        {"access_count": True},
        {"access_count": False},
        {"rrf": True},
        {"recency_weight": False},
    ],
    ids=["access-true", "access-false", "rrf-true", "recency-w-false"],
)
def test_final_score_rejects_bool_inputs(override):
    """Bool is an int subclass; ``float(True) == 1.0`` silently accepted
    it as the number. House policy (``store._require_finite_score``,
    ``_require_int_param``): bool is never a number."""
    with pytest.raises(StoreError) as raised:
        final_score(**{**_BASE, **override})
    assert raised.value.code == E_TYPE


# ---------------------------------------------------------------------------
# scoring.temporal_term
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "age_ms,half_life_ms,weight",
    [
        (0.0, 1000.0, float("nan")),
        (0.0, 1000.0, float("inf")),
        (float("nan"), 1000.0, 0.1),
        (float("inf"), 1000.0, 0.1),
        (0.0, float("nan"), 0.1),
        (0.0, float("-inf"), 0.1),
        (10**400, 1000.0, 0.1),
        (0.0, float("inf"), 0.1),
        (0.0, 10**400, 0.1),
    ],
    ids=["w-nan", "w-inf", "age-nan", "age-inf", "hl-nan", "hl--inf", "age-huge-int", "hl-inf", "hl-huge-int"],
)
def test_temporal_term_rejects_non_finite_when_present(age_ms, half_life_ms, weight):
    with pytest.raises(StoreError) as raised:
        temporal_term(age_ms, half_life_ms, weight, present_tense=True)
    assert raised.value.code == E_TYPE


@pytest.mark.parametrize(
    "age_ms,weight",
    [
        ("x", 0.1),
        (None, 0.1),
        (object(), 0.1),
        (0.0, "x"),
        (0.0, None),
        (0.0, object()),
    ],
    ids=["age-str", "age-none", "age-object", "w-str", "w-none", "w-object"],
)
def test_temporal_term_rejects_wrong_types_when_present(age_ms, weight):
    with pytest.raises(StoreError) as raised:
        temporal_term(age_ms, 1000.0, weight, present_tense=True)
    assert raised.value.code == E_TYPE


def test_temporal_term_short_circuit_skips_coercion():
    """Control: not-present or non-positive weight returns 0.0 *before* any
    coercion — pinned so a future reorder cannot turn the documented
    short-circuit into a raise on garbage inert inputs."""
    assert temporal_term("x", 1000.0, 0.1, present_tense=False) == 0.0
    assert temporal_term(0.0, 1000.0, 0.0, present_tense=True) == 0.0
    assert temporal_term(0.0, 1000.0, -1.0, present_tense=True) == 0.0


def test_temporal_term_present_tense_truthiness_is_accepted():
    """Control: ``present_tense`` is a flag, not a number — a truthy
    non-bool (the caller computed it) is honoured as-is."""
    assert temporal_term(0.0, 1000.0, 0.1, present_tense=1) == 0.1


# ---------------------------------------------------------------------------
# scoring.is_present_tense_query
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [123, 1.5, b"latest", ["latest"], {"q": 1}, object(), True],
    ids=["int", "float", "bytes", "list", "dict", "object", "bool"],
)
def test_is_present_tense_query_rejects_non_string(bad):
    """Non-str input used to raise raw ``re`` TypeError. The store taxonomy
    is the contract every other scope validator in this codebase uses."""
    with pytest.raises(StoreError) as raised:
        is_present_tense_query(bad)
    assert raised.value.code == E_TYPE


def test_is_present_tense_query_none_and_empty_are_false():
    """Controls: ``None`` (falsy) already returned False and empty string
    likewise — "no query text" is not an error, it is not-present."""
    assert is_present_tense_query(None) is False
    assert is_present_tense_query("") is False


# ---------------------------------------------------------------------------
# config finite gate: the production wall behind scoring's guard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,value",
    [
        ("recency_weight", float("nan")),
        ("recency_weight", float("inf")),
        ("freq_weight", float("nan")),
        ("temporal_weight", float("inf")),
        ("half_life_hours", float("nan")),
        ("half_life_hours", float("inf")),
        ("dense_weight", float("inf")),
        ("graph_weight", float("nan")),
        ("recency_weight", 10**400),
        ("persist_every_s", float("inf")),
    ],
    ids=[
        "recency-nan",
        "recency-inf",
        "freq-nan",
        "temporal-inf",
        "half-life-nan",
        "half-life-inf",
        "dense-inf",
        "graph-nan",
        "recency-huge-int",
        "persist-every-inf",
    ],
)
def test_config_rejects_non_finite_weights_on_direct_construction(tmp_path, field, value):
    """Control/defense-in-depth: ``_coerce`` rejects non-finite at load,
    but ``__post_init__`` only type-checks — a programmatic
    ``Config(recency_weight=nan)`` used to construct happily and poison
    every score. Now ``ConfigError`` at construction."""
    with pytest.raises(ConfigError):
        Config(home=tmp_path, embedder="hashing", vector_index="brute", **{field: value})


# ---------------------------------------------------------------------------
# recall.run_recall k guard (via store.query, which passes k unvalidated)
# ---------------------------------------------------------------------------


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


@pytest.mark.parametrize("bad", ["2", 2.9, True, None], ids=["str", "float", "bool", "none"])
def test_query_rejects_non_integer_k_typed(store, bad):
    """``store.query(k=...)`` forwards ``k`` raw into ``run_recall``, whose
    ``k < 1`` guard raised raw TypeError for str/None and silently coerced
    float/bool via ``int()``. ``store.recall`` already rejects all four
    with OMN-002 (test_hardening); query must match."""
    store.remember("cache ttl current note")
    with pytest.raises(StoreError) as raised:
        store.query(text="cache", k=bad)
    assert raised.value.code == E_TYPE
    assert "k must be" in str(raised.value)


def test_query_k_zero_and_negative_rejected(store):
    """Control: the pre-existing ``k < 1`` guard already raised OMN-002."""
    store.remember("cache ttl current note")
    for bad in (0, -3):
        with pytest.raises(StoreError) as raised:
            store.query(text="cache", k=bad)
        assert raised.value.code == E_TYPE


def test_recall_and_query_reject_non_string_query(store):
    """Controls: ``store.recall`` gates query type; ``store.query`` gates
    text/semantic type — both OMN-002, never a raw ``re``/encode error."""
    store.remember("cache ttl current note")
    for bad in (123, None, b"cache"):
        with pytest.raises(StoreError):
            store.recall(bad)
        with pytest.raises(StoreError):
            store.query(text=bad)


# ---------------------------------------------------------------------------
# recall helpers: _as_mapping / _compiled_pattern (previously unpinned)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value,expected",
    [
        ({"a": 1}, {"a": 1}),
        ('{"a": 1}', {"a": 1}),
        ("[1, 2]", {}),
        ('"just a string"', {}),
        ("42", {}),
        ("{not json", {}),
        (None, {}),
        (42, {}),
        ([1, 2], {}),
        (b'{"a": 1}', {}),
    ],
    ids=["dict", "json-obj", "json-list", "json-str", "json-num", "bad-json", "none", "int", "list-obj", "bytes-json"],
)
def test_as_mapping_tolerates_every_non_object(value, expected):
    """Audit C11: metadata is a JSON column that can hold any JSON value;
    the skill-trigger merge splats it, so non-objects must become ``{}``
    instead of raising ``TypeError: 'list' object is not a mapping``."""
    assert _as_mapping(value) == expected


def test_compiled_pattern_degrades_bad_regex_to_none():
    """Control: an importer-supplied bad regex caches as None (skipped,
    not fatal, not re-parsed) — recall must never die on stored data."""
    assert _compiled_pattern("a+") is not None
    assert _compiled_pattern("[unclosed") is None
    assert _compiled_pattern("[unclosed") is None  # cached, still None
