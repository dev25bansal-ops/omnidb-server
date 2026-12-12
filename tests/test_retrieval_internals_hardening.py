"""Retrieval-internals boundary pins (tick 55): rerank / fusion / tenant_schema.

Same contract as the rest of the boundary campaign, one layer down:
the pure helpers must refuse hostile inputs with their module's typed
error — never raw TypeError/ValueError/ZeroDivisionError/KeyError,
never silent NaN corruption — and the production path (store.recall /
run_recall) must surface the same typed refusal end-to-end.

Defects pinned (failed pre-fix):
- rerank.apply_reranker: a custom reranker returning None / non-list /
  non-dict entries / NaN scores escaped or corrupted results through
  recall (AttributeError/TypeError at the re-sort, or NaN scores
  silently returned). Built-ins also leaked raw errors on hostile
  result shapes (score=None/str, missing id, non-dict item).
- fusion.rrf: NaN/inf weights produced NaN/inf scores, k=-1 raised
  raw ZeroDivisionError, k=-60 silently inverted scores, non-numeric
  weights/k raised raw TypeErrors, bool silently coerced.
- fusion.fts_match_query: non-str input raised raw AttributeError.

Controls pinned (passed pre-fix): tenant_schema's whole surface is
already typed (TenantError at every helper, idempotent create/drop);
unknown reranker name (OMN-002); wrong-length/duplicate custom
reranker output (documented contract — the hook may drop/dup);
spec-dict weight keys are ignored by design (cfg weights govern)
while max_hops gates typed at the store; parse_marker is a tolerant
key parser with no production caller (its output is never trusted
as a tenant id — every consumer validates first).

Taxonomy choice: rerank refusals are StoreError(OMN-002) — the same
class+code apply_reranker already raises for an unknown name, and
the class CLI/MCP both handle. fusion refusals are ValueError with
the parameter named — rrf is a pure math helper whose existing
length-mismatch refusal is already ValueError (pinned in
test_fusion_values), and it has no OMN taxonomy of its own.
"""

from __future__ import annotations

import math

import pytest
from conftest import make_store

from omnidb_server import db as dbmod
from omnidb_server.fusion import fts_match_query, rrf
from omnidb_server.rerank import REGISTRY, apply_reranker
from omnidb_server.store import E_TYPE, StoreError
from omnidb_server.tenancy import TenantError
from omnidb_server.tenant_schema import (
    drop_tenant,
    fts_table_name,
    is_registered,
    list_registered,
    parse_marker,
    register_and_create,
)

_RANKINGS = [[1, 2, 3], [3, 2, 4]]


def _rows():
    return [
        {"id": 1, "content": "cache ttl", "score": 0.5, "recency": 0.9},
        {"id": 2, "content": "unrelated", "score": 0.1, "recency": 0.1},
    ]


# ---------------------------------------------------------------------------
# rerank.apply_reranker: output-shape validation (custom callables)
# ---------------------------------------------------------------------------


def _register_temp(name, fn):
    REGISTRY[name] = fn
    return name


@pytest.fixture()
def hostile_rerankers():
    """Custom rerankers returning hostile shapes, registered for the
    duration of one test and removed after (the registry is global)."""
    added = []

    def add(name, fn):
        _register_temp(name, fn)
        added.append(name)
        return name

    yield add
    for name in added:
        REGISTRY.pop(name, None)


@pytest.mark.parametrize(
    "make_out",
    [
        lambda r: None,
        lambda r: "not-a-list",
        lambda r: {"id": 1},
        lambda r: ["just-a-string"],
        lambda r: [None],
        lambda r: [{"id": 1}],  # no score key
        lambda r: [{"id": 1, "score": float("nan")}],
        lambda r: [{"id": 1, "score": float("inf")}],
        lambda r: [{"id": 1, "score": "hi"}],
        lambda r: [{"id": 1, "score": None}],
        lambda r: [{"score": 1.0}],  # no id key
    ],
    ids=[
        "none",
        "str",
        "dict",
        "str-item",
        "none-item",
        "no-score",
        "nan-score",
        "inf-score",
        "str-score",
        "none-score",
        "no-id",
    ],
)
def test_apply_reranker_refuses_hostile_output_shape(hostile_rerankers, make_out):
    """A custom reranker breaching the (query, results) -> results
    contract refuses typed, naming the reranker — instead of the
    AttributeError/TypeError/KeyError the breach used to raise at
    recall's re-sort, or NaN scores silently reaching the caller."""
    name = hostile_rerankers("tick55-hostile", lambda q, r: make_out(r))
    with pytest.raises(StoreError) as raised:
        apply_reranker(name, "q", _rows())
    assert raised.value.code == E_TYPE
    assert "tick55-hostile" in str(raised.value)


def test_apply_reranker_refuses_raising_callable_typed(hostile_rerankers):
    """A reranker that raises: the exception is chained under a typed
    StoreError naming the reranker (cause preserved), never the raw
    custom exception escaping recall."""

    def _boom(q, r):
        raise RuntimeError("custom reranker exploded")

    name = hostile_rerankers("tick55-boom", _boom)
    with pytest.raises(StoreError) as raised:
        apply_reranker(name, "q", _rows())
    assert raised.value.code == E_TYPE
    assert "tick55-boom" in str(raised.value)
    assert isinstance(raised.value.__cause__, RuntimeError)


@pytest.mark.parametrize(
    "bad",
    [
        {"score": "hi"},
        {"score": None},
        {"score": float("nan")},
        {"score": float("inf")},
    ],
    ids=["str-score", "none-score", "nan-score", "inf-score"],
)
@pytest.mark.parametrize("reranker", ["lexical_overlap", "recency_first"])
def test_builtin_rerankers_refuse_hostile_score_shapes(reranker, bad):
    """Built-ins assume recall-shaped rows; fed hostile scores they
    leaked ValueError/TypeError or propagated NaN. Now typed."""
    rows = _rows()
    rows[0] = {**rows[0], **bad}
    with pytest.raises(StoreError) as raised:
        apply_reranker(reranker, "cache", rows)
    assert raised.value.code == E_TYPE


@pytest.mark.parametrize("reranker", ["lexical_overlap", "recency_first"])
def test_builtin_rerankers_refuse_missing_id_and_non_dict(reranker):
    with pytest.raises(StoreError):
        apply_reranker(reranker, "q", [{"content": "x", "score": 1.0}])
    with pytest.raises(StoreError):
        apply_reranker(reranker, "q", ["just-a-string"])
    with pytest.raises(StoreError):
        apply_reranker(reranker, "q", None)


def test_apply_reranker_none_identity_preserved():
    """Control: the 'none' reranker returns the input list object
    itself (pinned in test_reranker) — validation must not copy."""
    rows = _rows()
    assert apply_reranker("none", "q", rows) is rows


def test_apply_reranker_wrong_length_and_duplicates_allowed(hostile_rerankers):
    """Controls (documented contract): a reranker may drop or
    duplicate rows — the hook's job is ordering, recall's re-sort
    and k-window still apply. Wrong-length and duplicate output
    pass validation untouched."""
    drop = hostile_rerankers("tick55-drop", lambda q, r: r[:1])
    assert apply_reranker(drop, "q", _rows()) == _rows()[:1]
    dup = hostile_rerankers("tick55-dup", lambda q, r: r + r[:1])
    out = apply_reranker(dup, "q", _rows())
    assert [row["id"] for row in out] == [1, 2, 1]


# ---------------------------------------------------------------------------
# rerank through the production path (store.recall)
# ---------------------------------------------------------------------------


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


def test_recall_with_hostile_custom_reranker_refuses_typed(store, hostile_rerankers):
    """End-to-end: a hostile custom reranker selected via
    store.recall(reranker=...) refuses typed OMN-002 naming the
    reranker — the escape is closed at the rerank seam, not just
    unit-level. The unreranked path is unaffected afterwards."""
    store.remember("the cache ttl is current")
    name = hostile_rerankers("tick55-e2e-none", lambda q, r: None)
    with pytest.raises(StoreError) as raised:
        store.recall("cache ttl", k=5, reranker=name)
    assert raised.value.code == E_TYPE
    assert "tick55-e2e-none" in str(raised.value)
    # store still usable on the plain path
    assert store.recall("cache ttl", k=5)


def test_recall_with_nan_score_reranker_refuses_typed(store, hostile_rerankers):
    def _nan(q, r):
        for item in r:
            item["score"] = float("nan")
        return r

    store.remember("the cache ttl is current")
    name = hostile_rerankers("tick55-e2e-nan", _nan)
    with pytest.raises(StoreError):
        store.recall("cache ttl", k=5, reranker=name)


def test_recall_unknown_reranker_still_typed(store):
    """Control: unknown names were already OMN-002 (QA-02)."""
    store.remember("the cache ttl is current")
    with pytest.raises(StoreError) as raised:
        store.recall("cache ttl", k=5, reranker="no-such-reranker")
    assert raised.value.code == E_TYPE


# ---------------------------------------------------------------------------
# fusion.rrf: typed/finite weights and k
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "override",
    [
        {"weights": [float("nan"), 1.0]},
        {"weights": [float("inf"), 1.0]},
        {"weights": [float("-inf"), 1.0]},
        {"weights": ["0.5", 1.0]},
        {"weights": [None, 1.0]},
        {"weights": [object(), 1.0]},
        {"weights": [True, 1.0]},
        {"weights": [False, 1.0]},
        {"k": -1},
        {"k": -60},
        {"k": "60"},
        {"k": 60.5},
        {"k": True},
        {"k": None},
        {"k": float("nan")},
        {"k": float("inf")},
    ],
    ids=[
        "w-nan",
        "w-inf",
        "w--inf",
        "w-str",
        "w-none",
        "w-object",
        "w-true",
        "w-false",
        "k--1",
        "k--60",
        "k-str",
        "k-float",
        "k-bool",
        "k-none",
        "k-nan",
        "k-inf",
    ],
)
def test_rrf_refuses_hostile_weights_and_k(override):
    """Pre-fix: NaN/inf weights poisoned every fused score, k=-1
    raised raw ZeroDivisionError, k=-60 silently inverted the
    ranking, bool/str/None weights and k leaked raw TypeErrors.
    Contract: k is an exact int >= 0; weights are finite numbers
    (bool rejected, house rule). Refusals are ValueError naming the
    parameter — rrf's existing mismatch refusal is ValueError too,
    and the layer has no OMN taxonomy of its own."""
    kwargs = {"k": 60, "weights": [1.0, 1.0]}
    kwargs.update(override)
    with pytest.raises(ValueError):
        rrf(_RANKINGS, **kwargs)


def test_rrf_k_zero_is_legal():
    """Control: k=0 is the classical boundary (1/(p+1) terms) and
    was always well-defined — the gate is >= 0, not >= 1."""
    scores = rrf([[7]], k=0)
    assert scores == {7: 1.0}
    assert all(math.isfinite(v) for v in scores.values())


def test_rrf_negative_weight_is_legal_but_finite():
    """Control: a negative (finite) weight is a tuning choice the
    math defines (leg exclusion by sign); only non-finite refuses."""
    scores = rrf(_RANKINGS, weights=[-1.0, 1.0])
    assert all(math.isfinite(v) for v in scores.values())


def test_rrf_rejects_non_iterable_ranking_typed():
    with pytest.raises(ValueError):
        rrf([None])
    with pytest.raises(ValueError):
        rrf(None)


def test_rrf_id_types_pass_through():
    """Control: id *values* are opaque keys — str/float ids round-
    trip as dict keys exactly as the caller supplied them (recall
    only ever passes int ids; rrf does not police key types)."""
    assert set(rrf([["1", "2"]])) == {"1", "2"}
    assert set(rrf([[1.9, 2.0]])) == {1.9, 2.0}


# ---------------------------------------------------------------------------
# fusion.fts_match_query: typed text parameter
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad",
    [123, 1.5, b"cache", ["cache"], {"q": 1}, object(), True],
    ids=["int", "float", "bytes", "list", "dict", "object", "bool"],
)
def test_fts_match_query_rejects_non_string(bad):
    """Pre-fix: raw AttributeError ('int' object has no attribute
    'lower'). Now ValueError naming the parameter — fts_match_query
    is a pure helper whose sibling refusals are ValueErrors."""
    with pytest.raises(ValueError, match="text"):
        fts_match_query(bad)


def test_fts_match_query_none_is_empty_expression():
    """Control: None is the 'no query text' case run_recall already
    tolerates (its caller gates query type at the store seam, and
    the empty expression skips the sparse leg)."""
    assert fts_match_query(None) == ""


# ---------------------------------------------------------------------------
# tenant_schema: controls (already typed everywhere)
# ---------------------------------------------------------------------------

_HOSTILE_TENANTS = [
    "",
    "a" * 65,
    "café",
    "北京",
    "a/b",
    "../evil",
    "..",
    ".hidden",
    "a b",
    "a'b",
    'a"b',
    "a;b",
    None,
    123,
    True,
    b"acme",
]
_HOSTILE_IDS = [
    "empty",
    "65-chars",
    "unicode-e",
    "unicode-cjk",
    "slash",
    "traversal",
    "dotdot",
    "dot-prefix",
    "space",
    "squote",
    "dquote",
    "semicolon",
    "none",
    "int",
    "bool",
    "bytes",
]


@pytest.fixture()
def meta_conn(tmp_path):
    conn = dbmod.connect(tmp_path)
    try:
        yield conn
    finally:
        conn.close()


@pytest.mark.parametrize("tenant", _HOSTILE_TENANTS, ids=_HOSTILE_IDS)
def test_fts_table_name_refuses_hostile_tenants_typed(tenant):
    with pytest.raises(TenantError):
        fts_table_name(tenant)


@pytest.mark.parametrize("tenant", _HOSTILE_TENANTS, ids=_HOSTILE_IDS)
def test_tenant_lifecycle_refuses_hostile_tenants_typed(meta_conn, tenant):
    """Every lifecycle entry validates before touching SQL: no table
    created, no marker written, no path effect from a hostile id."""
    with pytest.raises(TenantError):
        register_and_create(meta_conn, tenant)
    with pytest.raises(TenantError):
        is_registered(meta_conn, tenant)
    with pytest.raises(TenantError):
        drop_tenant(meta_conn, tenant)
    assert list_registered(meta_conn) == []


@pytest.mark.parametrize(
    "tenant,expected",
    [
        ("a" * 64, '"' + "fts_" + "a" * 64 + '"'),
        ("a--b", '"fts_a--b"'),
        ("acme-prod_1", '"fts_acme-prod_1"'),
        ("A", '"fts_A"'),
    ],
    ids=["64-chars", "double-hyphen", "hyphen-underscore", "single"],
)
def test_fts_table_name_accepts_boundary_valid_tenants(tenant, expected):
    """Controls: exactly-64 chars is legal (the cap is >64 refuses);
    hyphens/underscores/mixed case are the legitimate charset."""
    assert fts_table_name(tenant) == expected


def test_parse_marker_is_a_tolerant_parser_by_design():
    """Control: parse_marker does NOT validate — it extracts whatever
    follows the prefix (including '' or hostile text) because it has
    no production caller in this tree; anything consuming its output
    validates via validate_tenant_id first (every tenant_schema
    entry point does). Pinned so the tolerance is a recorded
    decision, not an oversight."""
    assert parse_marker("tenant_fts:acme") == "acme"
    assert parse_marker("other_key") is None
    assert parse_marker("tenant_fts:") == ""
    assert parse_marker("tenant_fts:../evil") == "../evil"
    assert parse_marker(None) is None
    assert parse_marker(123) is None


# ---------------------------------------------------------------------------
# graph budgets + spec weights: layering controls (store gates)
# ---------------------------------------------------------------------------


def test_query_spec_weight_keys_are_ignored_by_design(store):
    """Spec-dict weight smuggling is inert: store.query never reads
    weight keys from the spec (cfg dense/sparse/graph weights govern,
    validated finite at Config load — tick 47). Hostile values under
    unknown keys change nothing and raise nothing."""
    store.remember("the cache ttl is current note")
    baseline = [r["id"] for r in store.query(text="cache ttl")]
    for spec in (
        {"text": "cache ttl", "dense_weight": float("nan")},
        {"text": "cache ttl", "dense_weight": "x"},
        {"text": "cache ttl", "bogus_weight": -1},
    ):
        assert [r["id"] for r in store.query(spec=spec)] == baseline


@pytest.mark.parametrize(
    "spec",
    [
        {"text": "cache", "max_hops": "2"},
        {"text": "cache", "max_hops": 2.5},
        {"text": "cache", "max_hops": True},
        {"text": "cache", "graph": {"hops": "2"}},
    ],
    ids=["hops-str", "hops-float", "hops-bool", "graph-hops-str"],
)
def test_query_max_hops_gates_typed_at_store(store, spec):
    """Control: max_hops (both spellings) passes the store's
    exact-int gate — OMN-002 before any traversal work."""
    store.remember("the cache ttl is current note")
    with pytest.raises(StoreError) as raised:
        store.query(spec=spec)
    assert raised.value.code == E_TYPE
    assert "max_hops" in str(raised.value)


def test_query_max_hops_huge_is_defined_behaviour(store):
    """Control: a huge-but-valid int max_hops is accepted; traversal
    is bounded by the live graph and the expand budget, so the call
    completes over the tiny fixture. (No clamping contract exists at
    this layer — pinned as the defined behaviour.)"""
    a = store.remember("graph seed cache note")["id"]
    b = store.remember("graph peer cache note")["id"]
    store.link(a, b)
    rows = store.query(spec={"text": "cache", "max_hops": 10**6})
    assert rows
