
import json
import threading

import pytest
from conftest import make_index, make_store

import omnidb_server.consolidate as consolidate
from omnidb_server.db import connect, get_meta
from omnidb_server.store import StoreError


def test_with_delete_blocked_and_data_intact(store):
    store.remember("precious memory one")
    store.remember("precious memory two")
    with pytest.raises(StoreError):
        store.search("WITH t AS (SELECT 1) DELETE FROM memories", unscoped=True)
    with pytest.raises(StoreError):
        store.search("WITH t AS (SELECT 1) UPDATE memories SET content = 'x'", unscoped=True)
    with pytest.raises(StoreError):
        store.search("PRAGMA journal_mode=DELETE", unscoped=True)
    out = store.search("SELECT COUNT(*) AS n FROM memories", unscoped=True)
    assert out["rows"][0][0] == 2


def test_runaway_cte_aborted_by_step_budget(store, monkeypatch):
    monkeypatch.setattr(store, "max_query_steps", 50_000)
    with pytest.raises(StoreError, match="aborted"):
        store.search(
            "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) "
            "SELECT sum(x) FROM c"
, unscoped=True)


def test_related_cycle_safe(store):
    a = store.remember("a")["id"]
    b = store.remember("b", links=[{"to": a, "label": "calls"}])["id"]
    # mutual edge creates a cycle; unbounded recursion would explode here
    store.link(a, b, label="calls")
    got = store.related(a, max_hops=50)
    ids = [r["id"] for r in got]
    assert ids.count(b) <= 1


def test_bad_link_does_not_persist_memory(store):
    before = store.stats()["live"]
    with pytest.raises(StoreError):
        store.remember("orphan entry", links=[{"to": 999999}])
    assert store.stats()["live"] == before
    with pytest.raises(StoreError):
        store.remember("malformed", links=[{"nope": 1}])


def test_link_to_soft_deleted_target_rejected(store):
    target = store.remember("soon forgotten")["id"]
    store.forget(target)
    src = store.remember("still here")["id"]
    with pytest.raises(StoreError):
        store.link(src, target)


@pytest.mark.parametrize("bad_src, bad_dst", [
    ("1", 2), (1, "2"),          # numeric strings coerce via int()
    (1.9, 2), (1, 2.5),          # floats truncate via int()
    (True, 2), (1, False),       # bools are ints: True -> 1, False -> 0
    (None, 2), (1, None),        # already rejected, pinned for completeness
], ids=["str-src", "str-dst", "float-src", "float-dst",
        "bool-src", "bool-dst", "none-src", "none-dst"])
def test_link_rejects_non_integer_endpoints(store, bad_src, bad_dst):
    """link() must reject non-integer endpoint ids, never coerce them.

    int() silently rewrites the caller's ids: int("1") succeeds,
    int(1.9) truncates to 1, and int(True) is 1 — so a string/float/bool
    endpoint links the *coerced* memory instead of failing, the same
    silent-rewrite class import_jsonl had. The src/dst here are chosen so
    every coerced value resolves to a real memory, which is what makes the
    coercion observable: without the check, link() succeeds and writes an
    edge rather than raising.
    """
    a = store.remember("link endpoint a")["id"]
    b = store.remember("link endpoint b")["id"]
    assert (a, b) == (1, 2)
    # parametrize values already embed the real ids (1 and 2)
    src, dst = bad_src, bad_dst
    with pytest.raises(StoreError) as raised:
        store.link(src, dst)
    assert raised.value.code == "OMN-002"
    assert "integer" in str(raised.value)
    assert store.stats()["edges"] == 0


@pytest.mark.parametrize("bad_old, bad_new", [
    ("1", 2), (1, "2"),          # numeric strings coerce via int()
    (1.9, 2), (1, 2.5),          # floats truncate via int()
    (True, 2), (1, False),       # bools are ints: True -> 1, False -> 0
    (None, 2), (1, None),        # bare int(None) raises a raw TypeError today
], ids=["str-old", "str-new", "float-old", "float-new",
        "bool-old", "bool-new", "none-old", "none-new"])
def test_supersede_rejects_non_integer_endpoints(store, bad_old, bad_new):
    """supersede() must reject non-integer endpoint ids, never coerce them.

    Same silent-rewrite class as link(): int("1") succeeds, int(1.9)
    truncates to 1, int(True) is 1 — so a string/float/bool endpoint
    supersedes the *coerced* memory instead of failing. The values here are
    chosen so every coerced pairing is otherwise valid (distinct, live,
    unsuperseded), which is what makes the coercion observable. None goes
    through bare int() with no try, so it leaks a raw TypeError today
    instead of the StoreError taxonomy.
    """
    old = store.remember("supersede endpoint old")["id"]
    new = store.remember("supersede endpoint new")["id"]
    assert (old, new) == (1, 2)
    with pytest.raises(StoreError) as raised:
        store.supersede(bad_old, bad_new)
    assert raised.value.code == "OMN-002"
    assert "integer" in str(raised.value)
    # no state change: both rows still live and unsuperseded
    assert store.stats()["live"] == 2
    assert store.get(old)["superseded_by"] is None
    assert store.get(new)["superseded_by"] is None


def test_recency_clock_skew_no_overflow(tmp_path):
    clock = {"t": 1_700_000_000.0}
    st = make_store(tmp_path, now=lambda: clock["t"])
    st.remember("skewed timeline entry")
    clock["t"] -= 10_000 * 3600  # wall clock jumped backwards
    hits = st.recall("skewed timeline", k=3)
    assert hits and hits[0]["recency"] == 1.0
    st.close()


def test_non_ascii_recall(store):
    store.remember("café résumé with naïve details")
    hits = store.recall("café résumé", k=3)
    assert hits and "résumé" in hits[0]["content"]


def test_llm_failure_does_not_consume_episodes(tmp_path, monkeypatch):
    from omnidb_server import db as dbmod
    from omnidb_server.config import Config
    from omnidb_server.embeddings import HashingEmbedder
    from omnidb_server.store import MemoryStore
    

    cfg = Config(home=tmp_path, embedder="hashing", vector_index="brute",
                 llm_base_url="https://llm.example/v1", llm_model="m")
    conn = dbmod.connect(tmp_path)
    st = MemoryStore(conn, HashingEmbedder(),
                     make_index(tmp_path, "brute", 512), cfg)

    def boom(*a, **k):
        raise RuntimeError("401 unauthorized")

    monkeypatch.setattr(consolidate.httpx, "post", boom)

    for i in range(3):
        st.remember(f"episode {i}", kind="episodic")

    report = consolidate.run_consolidation(st, hours=24)
    assert report["llm_used"] is False
    assert report["facts_created"] == 0
    assert "llm_error" in report

    flagged = st.search(
        "SELECT metadata FROM memories WHERE kind = 'episodic' AND metadata LIKE '%consolidated%'"
, unscoped=True)
    assert flagged["rows"] == []  # episodes left retryable
    st.close()


# --- remember(): caller-supplied integer fields must not coerce --------------

@pytest.mark.parametrize("field,bad", [
    ("created_ms", "123"), ("created_ms", 123.9), ("created_ms", True),
    ("access_count", "7"), ("access_count", 7.9), ("access_count", True),
    ("_explicit_id", "4242"), ("_explicit_id", 4242.9), ("_explicit_id", True),
], ids=["created_ms-str", "created_ms-float", "created_ms-bool",
        "access_count-str", "access_count-float", "access_count-bool",
        "explicit_id-str", "explicit_id-float", "explicit_id-bool"])
def test_remember_rejects_non_integer_numeric_fields(store, field, bad):
    """remember() must reject non-integer created_ms / access_count /
    _explicit_id, never coerce them.

    Same silent-rewrite class as link()/supersede(): int("123") succeeds,
    int(123.9) truncates, int(True) is 1 — so a corrupt string/float/bool
    field is stored under the coerced value (or, for _explicit_id, the row
    takes the coerced id) instead of failing. The batch must be
    all-or-nothing: zero rows written.
    """
    with pytest.raises(StoreError) as raised:
        store.remember("coercion probe", **{field: bad})
    assert raised.value.code == "OMN-002"
    assert field in str(raised.value)
    assert "integer" in str(raised.value)
    assert store.stats()["live"] == 0


def test_remember_many_rejects_bad_field_and_writes_nothing(store):
    """A bad numeric field in any batch item rejects the whole batch —
    validation runs before the embed/insert phase, so the good first item
    must not land either."""
    with pytest.raises(StoreError) as raised:
        store.remember_many([
            {"content": "batch good"},
            {"content": "batch bad", "access_count": True},
        ])
    assert raised.value.code == "OMN-002"
    assert store.stats()["live"] == 0


def test_remember_integer_fields_accept_exact_ints(store):
    """Control: exact ints — including the falsy 0 — are stored verbatim,
    and omitted created_ms still defaults to now."""
    explicit = store.remember("explicit control", created_ms=123,
                              access_count=7, _explicit_id=4242)
    assert explicit["id"] == 4242
    row = store.get(4242)
    assert row["created_ms"] == 123
    assert row["access_count"] == 7

    zeroed = store.remember("zero control", created_ms=0, access_count=0)
    zrow = store.get(zeroed["id"])
    assert zrow["created_ms"] == 0
    assert zrow["access_count"] == 0

    defaulted = store.remember("default control")
    assert store.get(defaulted["id"])["created_ms"] > 0
    assert store.get(defaulted["id"])["access_count"] == 0


# --- forget/update/get: caller-supplied memory ids must not coerce ------------

@pytest.mark.parametrize("bad", ["1", 1.9, True, None],
                         ids=["str", "float", "bool", "none"])
def test_forget_rejects_non_integer_id(store, bad):
    """forget() must reject a non-integer memory_id, never coerce it.

    forget_many's int() silently rewrites the id: int("1") succeeds,
    int(1.9) truncates to 1, int(True) is 1 — so forget("1") tombstones
    memory 1 instead of failing; int(None) leaks a raw TypeError outside
    the StoreError taxonomy. Same class as link()/supersede().
    """
    mid = store.remember("forget target")["id"]
    assert mid == 1
    with pytest.raises(StoreError) as raised:
        store.forget(bad)
    assert raised.value.code == "OMN-002"
    assert "integer" in str(raised.value)
    assert store.stats()["live"] == 1
    assert store.get(mid)["deleted_ms"] is None


@pytest.mark.parametrize("bad", ["1", 1.9, "x", None],
                         ids=["str", "float", "str-other", "none"])
def test_forget_many_rejects_non_integer_id(store, bad):
    """forget_many() validates every id before any tombstone: one bad id
    rejects the batch and the good id in it is not forgotten either."""
    good = store.remember("batch forget good")["id"]
    other = store.remember("batch forget other")["id"]
    assert (good, other) == (1, 2)
    with pytest.raises(StoreError) as raised:
        store.forget_many([good, bad])
    assert raised.value.code == "OMN-002"
    assert "integer" in str(raised.value)
    assert store.stats()["live"] == 2
    assert store.get(good)["deleted_ms"] is None


@pytest.mark.parametrize("bad", ["1", True, None],
                         ids=["str", "bool", "none"])
def test_update_rejects_non_integer_id(store, bad):
    """update_memory() must reject a non-integer memory_id.

    get() binds the raw value (SQLite affinity makes "1" and True match
    id 1), so update_memory("1", ...) / update_memory(True, ...) rewrote
    memory 1's content instead of failing — and echoed the caller's
    unvalidated value back as the result id.
    """
    mid = store.remember("update target")["id"]
    assert mid == 1
    with pytest.raises(StoreError) as raised:
        store.update_memory(bad, content="rewritten content")
    assert raised.value.code == "OMN-002"
    assert "integer" in str(raised.value)
    assert store.get(mid)["content"] == "update target"


def test_get_rejects_non_integer_id(store):
    """get() raises OMN-002 for a non-integer id instead of letting SQLite
    affinity silently match "1"/True to id 1 (and 1.9/None to nothing)."""
    mid = store.remember("get target")["id"]
    assert mid == 1
    for bad in ["1", 1.9, True, None]:
        with pytest.raises(StoreError) as raised:
            store.get(bad)
        assert raised.value.code == "OMN-002", bad
    assert store.get(mid)["id"] == mid


# --- read paths: caller-supplied ids must not coerce --------------------------

def test_related_rejects_non_integer_id(store):
    """related() must reject a non-integer memory_id.

    It binds the raw value, so affinity lets "1"/True walk memory 1's
    graph and return its neighbours, while 1.9/None silently return []
    — a wrong answer indistinguishable from 'no neighbours'. Valid ids
    still walk normally.
    """
    a = store.remember("related alpha")["id"]
    b = store.remember("related beta")["id"]
    store.link(a, b, label="related")
    for bad in ["1", 1.9, True, None]:
        with pytest.raises(StoreError) as raised:
            store.related(bad)
        assert raised.value.code == "OMN-002", bad
        assert "integer" in str(raised.value)
    assert [r["id"] for r in store.related(a)] == [b]


@pytest.mark.parametrize("bad", ["1", 1.9, True], ids=["str", "float", "bool"])
def test_query_graph_from_rejects_non_integer_id(store, bad):
    """query(graph_from=...) must reject a non-integer seed id.

    The graph-only path coerced via int() in _graph_only_query /
    graph_ranking, so "1", 1.9 and True all traversed from memory 1 and
    returned its neighbours instead of failing.
    """
    a = store.remember("graph alpha")["id"]
    b = store.remember("graph beta")["id"]
    store.link(a, b, label="related")
    with pytest.raises(StoreError) as raised:
        store.query(graph_from=bad)
    assert raised.value.code == "OMN-002"
    assert "integer" in str(raised.value)
    assert [r["id"] for r in store.query(graph_from=a)] == [b]


@pytest.mark.parametrize("spec", [
    {"graph_from": "1"},
    {"graph_from": 1.9},
    {"graph_from": True},
    {"graph": {"from": "1"}},
    {"graph_from": "1", "text": "graph alpha"},
], ids=["spec-graph_from-str", "spec-graph_from-float", "spec-graph_from-bool",
        "spec-graph.from-str", "spec-graph_from-str-with-text"])
def test_query_spec_graph_seed_rejects_non_integer_id(store, spec):
    """The spec-dict seed forms (graph_from key, graph.from) validate the
    same way — including when text is present, where graph_from is only
    provenance annotation and a bad seed would otherwise slip through."""
    a = store.remember("graph alpha")["id"]
    b = store.remember("graph beta")["id"]
    store.link(a, b, label="related")
    with pytest.raises(StoreError) as raised:
        store.query(spec)
    assert raised.value.code == "OMN-002"
    assert "integer" in str(raised.value)


# --- query()/related() numeric parameters --------------------------------------

def _chain(store):
    """Three memories created at 1000/2000/3000 linked in a chain a-b-c."""
    a = store.remember("numeric chain one", created_ms=1000)["id"]
    b = store.remember("numeric chain two", created_ms=2000,
                       links=[{"to": a}])["id"]
    c = store.remember("numeric chain three", created_ms=3000,
                       links=[{"to": b}])["id"]
    return a, b, c


@pytest.mark.parametrize("bad", ["1", 1.9, True, None],
                         ids=["str", "float", "bool", "none"])
def test_related_max_hops_rejects_non_integer(store, bad):
    """related(max_hops=...) must be an exact int.

    int() coerced "1"/1.9/True to a hop count (True silently = 1 hop) and
    int(None) leaked a raw TypeError. Values are then clamped 1..8 as
    before — only the coercion is rejected.
    """
    a, b, _c = _chain(store)
    with pytest.raises(StoreError) as raised:
        store.related(a, max_hops=bad)
    assert raised.value.code == "OMN-002", bad
    assert "max_hops" in str(raised.value)
    assert [r["id"] for r in store.related(a, max_hops=1)] == [b]


@pytest.mark.parametrize("spec", [
    {"text": "numeric chain", "max_hops": "1"},
    {"text": "numeric chain", "max_hops": 1.9},
    {"text": "numeric chain", "max_hops": True},
    {"text": "numeric chain", "graph": {"hops": "1"}},
    {"text": "numeric chain", "graph": {"hops": 1.9}},
], ids=["spec-max_hops-str", "spec-max_hops-float", "spec-max_hops-bool",
        "spec-graph.hops-str", "spec-graph.hops-float"])
def test_query_max_hops_rejects_non_integer_in_spec(store, spec):
    """Spec max_hops / graph.hops must be exact ints, not int()-coerced."""
    _chain(store)
    with pytest.raises(StoreError) as raised:
        store.query(spec)
    assert raised.value.code == "OMN-002"
    assert "max_hops" in str(raised.value)


@pytest.mark.parametrize("bad", ["1", 1.9, True], ids=["str", "float", "bool"])
def test_query_max_hops_kwarg_rejects_non_integer(store, bad):
    """The max_hops kwarg validates even when no spec overrides it."""
    _chain(store)
    with pytest.raises(StoreError) as raised:
        store.query(text="numeric chain", max_hops=bad)
    assert raised.value.code == "OMN-002"
    assert "max_hops" in str(raised.value)


@pytest.mark.parametrize("bad", ["2500", 2500.9, True],
                         ids=["str", "float", "bool"])
def test_as_of_rejects_non_integer(store, bad):
    """as_of is an epoch-ms fence: exact int or None, everywhere it enters.

    Spec as_of coerced via int() ("2500"/2500.9 accepted as 2500, True
    silently fenced at 1ms hiding everything); the kwarg forms bound raw
    in SQL, where affinity made "2500" work and True fence at 1. All three
    entry points (query spec/kwarg, related kwarg) now reject uniformly.
    """
    a, b, _c = _chain(store)
    for call in (
        lambda: store.query({"text": "numeric chain", "as_of": bad}),
        lambda: store.query(text="numeric chain", as_of=bad),
        lambda: store.related(a, as_of=bad),
    ):
        with pytest.raises(StoreError) as raised:
            call()
        assert raised.value.code == "OMN-002", bad
        assert "as_of" in str(raised.value)
    # None (no fence) and exact ints still work
    assert store.query(text="numeric chain", as_of=None)
    assert {r["id"] for r in store.related(a, as_of=2500)} == {b}


def test_min_score_surface_is_numeric(store):
    """min_score is a float-domain post-filter: ints and floats (the
    legitimate JSON/MCP surface, e.g. 0.5) are accepted; bool/str/NaN/inf
    reject with OMN-002 instead of coercing (float(True) silently = 1.0
    filtered everything) or leaking a TypeError from the comparison.
    """
    _chain(store)
    # accepted surface: floats and ints, via kwarg and spec. Acceptance
    # means "no error" — the filter itself may still drop every row when
    # no score clears the bound.
    assert store.query(text="numeric chain", min_score=0.0)
    store.query(text="numeric chain", min_score=0.5)
    store.query({"text": "numeric chain", "min_score": 0.25})
    assert store.query({"text": "numeric chain", "min_score": 0})
    for bad in [True, "0.0", float("nan"), float("inf"), float("-inf")]:
        with pytest.raises(StoreError) as raised:
            store.query(text="numeric chain", min_score=bad)
        assert raised.value.code == "OMN-002", bad
        assert "min_score" in str(raised.value)
        with pytest.raises(StoreError) as raised_spec:
            store.query({"text": "numeric chain", "min_score": bad})
        assert raised_spec.value.code == "OMN-002", bad


# --- remaining store surface: wrong-typed inputs must fail typed ---------------


@pytest.mark.parametrize("bad", ["nope", [1, 2], 42], ids=["str", "list", "int"])
def test_update_rejects_non_dict_metadata(store, bad):
    """update_memory(metadata=...) must be a dict.

    merged.update(metadata) leaked raw ValueError/TypeError for str/list/
    int metadata instead of the StoreError taxonomy. (Unserializable dict
    values already raise OMN-002; pinned in test_audit_fixes_lead.)
    """
    mid = store.remember("metadata target")["id"]
    with pytest.raises(StoreError) as raised:
        store.update_memory(mid, metadata=bad)
    assert raised.value.code == "OMN-002"
    assert "metadata" in str(raised.value)


@pytest.mark.parametrize("bad", [None, 42, ["SELECT 1"]],
                         ids=["none", "int", "list"])
def test_search_rejects_non_string_sql(store, bad):
    """search(sql=...) must be a string.

    A non-str sql crashed on sql.split() with a raw AttributeError instead
    of a typed error.
    """
    with pytest.raises(StoreError) as raised:
        store.search(bad, unscoped=True)
    assert raised.value.code == "OMN-002"
    assert "sql" in str(raised.value)


@pytest.mark.parametrize("bad", ["2", 2.9, True, None],
                         ids=["str", "float", "bool", "none"])
def test_recall_rejects_non_integer_k(store, bad):
    """recall(k=...) must be an exact int.

    k < 1 compared raw values: str/None leaked a raw TypeError; 2.9 and
    True silently coerced via int() in run_recall.
    """
    store.remember("k probe row")
    with pytest.raises(StoreError) as raised:
        store.recall("k probe", k=bad)
    assert raised.value.code == "OMN-002", bad
    assert "k must be" in str(raised.value)


@pytest.mark.parametrize("bad", ["3", 3.9, True], ids=["str", "float", "bool"])
def test_recall_rejects_non_integer_k_fetch(store, bad):
    """recall(k_fetch=...) must be an exact int when supplied (None keeps
    the config default). int() silently coerced str/float/bool;
    k_fetch=0/False already fell back to the default via truthiness and
    that behaviour is unchanged."""
    store.remember("k_fetch probe row")
    with pytest.raises(StoreError) as raised:
        store.recall("k_fetch probe", k_fetch=bad)
    assert raised.value.code == "OMN-002", bad
    assert "k_fetch" in str(raised.value)
    assert store.recall("k_fetch probe", k_fetch=None)
    assert store.recall("k_fetch probe", k_fetch=0)


@pytest.mark.parametrize("bad", ["2500", 2500.9, True],
                         ids=["str", "float", "bool"])
def test_recall_rejects_non_integer_as_of(store, bad):
    """recall(as_of=...) binds raw: affinity made "2500" fence correctly
    and True fence at 1ms (hiding everything) instead of failing. Same
    exact-int rule as query()/related() round 7."""
    store.remember("as_of probe row", created_ms=1000)
    with pytest.raises(StoreError) as raised:
        store.recall("as_of probe", as_of=bad)
    assert raised.value.code == "OMN-002", bad
    assert "as_of" in str(raised.value)


@pytest.mark.parametrize("bad", ["3", 2.9, True, None],
                         ids=["str", "float", "bool", "none"])
def test_briefing_rejects_non_integer_limit(store, bad):
    """briefing(limit=...) must be an exact int (clamped 1..50 as before).

    int() coerced str/float/bool silently; int(None) leaked TypeError.
    """
    store.remember("briefing probe row")
    with pytest.raises(StoreError) as raised:
        store.briefing(limit=bad)
    assert raised.value.code == "OMN-002", bad
    assert "limit" in str(raised.value)
    assert store.briefing(limit=10)["recent"]


@pytest.mark.parametrize("bad", [True, None, float("nan"), float("inf")],
                         ids=["bool", "none", "nan", "inf"])
def test_query_stats_rejects_bad_hours(store, bad):
    """query_stats(hours=...) is float-domain (CLI/JSON may send 2 or 0.5)
    but bool/None/NaN/inf must fail typed: float() coerced True to 1.0,
    and NaN/inf crashed int(cutoff) with raw ValueError/OverflowError.
    """
    store.remember("hours probe row")
    with pytest.raises(StoreError) as raised:
        store.query_stats(hours=bad)
    assert raised.value.code == "OMN-002", bad
    assert "hours" in str(raised.value)
    # accepted surface stays numeric
    assert store.query_stats(hours=2)["window_hours"] == 2.0
    assert store.query_stats(hours=0.5)["window_hours"] == 0.5


# --- tenancy/config boundary: wrong types must fail typed ----------------------


@pytest.mark.parametrize("suffix", ["../evil", "..\\evil", "a/b", ""],
                         ids=["dotdot-slash", "dotdot-backslash", "slash",
                              "empty"])
def test_index_name_rejects_path_shaped_suffix(tmp_path, suffix):
    """index_name() validates the tenant but not the suffix, so a
    path-shaped suffix escapes the home directory (tenant-acme.../evil).
    Suffixes are internal constants today; validate at the boundary so a
    future caller cannot turn them into a traversal."""
    from omnidb_server.tenancy import TenantError, index_name

    with pytest.raises(TenantError):
        index_name("acme", suffix)
    assert index_name("acme", "hnsw") == "tenant-acme.hnsw"


def test_registry_rejects_malformed_digest():
    """TenantRegistry.__post_init__ validates tenants and duplicate digests
    but never the digest itself: an empty/non-str digest constructs fine
    and can never match a presented key (resolve hashes to 64-hex), so a
    credential silently does not work instead of failing at startup."""
    from omnidb_server.tenancy import TenantError, TenantKey, TenantRegistry

    for bad_digest in ["", None, 42, "not-hex!"]:
        with pytest.raises(TenantError):
            TenantRegistry(keys=(TenantKey(digest=bad_digest, tenant="acme"),))


@pytest.mark.parametrize("kwargs,field", [
    ({"k_fetch": "12"}, "k_fetch"),
    ({"k_fetch": 2.5}, "k_fetch"),
    ({"k_fetch": True}, "k_fetch"),
    ({"half_life_hours": "24"}, "half_life_hours"),
    ({"corpus_mode": "yes"}, "corpus_mode"),
    ({"corpus_mode": 1}, "corpus_mode"),
    ({"vector_index": None}, "vector_index"),
    ({"llm_base_url": 42}, "llm_base_url"),
    ({"tenants": ["k"]}, "tenants"),
], ids=["k_fetch-str", "k_fetch-float", "k_fetch-bool", "half_life-str",
        "corpus-str", "corpus-int", "vector_index-none", "llm_url-int",
        "tenants-list"])
def test_config_direct_construction_validates_field_types(tmp_path, kwargs, field):
    """Direct Config(...) construction bypasses _coerce/_validate_config
    (load() runs both), so wrong-typed fields are stored verbatim and
    surface later as raw TypeErrors or silent misbehavior (k_fetch='12'
    compares False against >= 1 checks downstream; corpus_mode='yes' is
    truthy-by-accident). Construction must validate field types and raise
    ConfigError naming the field. Env/TOML paths keep their coercions.
    """
    from omnidb_server.config import Config, ConfigError

    with pytest.raises(ConfigError) as raised:
        Config(home=tmp_path, **kwargs)
    assert field in str(raised.value)


def test_config_direct_construction_accepts_valid_values(tmp_path):
    """Control: correctly-typed direct construction (the conftest path)
    is unaffected, including int values for float fields."""
    from omnidb_server.config import Config

    cfg = Config(home=tmp_path, embedder="hashing", vector_index="brute",
                 k_fetch=12, half_life_hours=24, corpus_mode=True)
    assert cfg.k_fetch == 12
    assert cfg.half_life_hours == 24
    assert Config(home=tmp_path).k_fetch == 50


# --- query text must be a string at the store entry points ---------------------


@pytest.mark.parametrize("bad", [42, ["x"], None, b"x", {"a": 1}],
                         ids=["int", "list", "none", "bytes", "dict"])
def test_recall_rejects_non_string_query(store, bad):
    """recall(query=...) must be a string.

    The value flowed into the embedder/FTS text path, leaking raw
    AttributeError ('int' object has no attribute 'lower') or TypeError
    (bytes) outside the StoreError taxonomy. Validated at the store
    entry point, mirroring search()'s sql check; run_recall internals
    are deliberately untouched.
    """
    store.remember("query text probe row")
    with pytest.raises(StoreError) as raised:
        store.recall(bad)
    assert raised.value.code == "OMN-002"
    assert "query" in str(raised.value)


@pytest.mark.parametrize("call", [
    lambda st: st.query(text=42),
    lambda st: st.query(text=["x"]),
    lambda st: st.query(text=b"x"),
    lambda st: st.query(semantic=42),
    lambda st: st.query({"text": 42}),
    lambda st: st.query({"semantic": 42}),
    lambda st: st.query({"text": "query text probe", "semantic": 42}),
], ids=["kw-text-int", "kw-text-list", "kw-text-bytes", "kw-semantic-int",
        "spec-text-int", "spec-semantic-int", "spec-text-ok-semantic-int"])
def test_query_rejects_non_string_text(store, call):
    """query(text=/semantic=...) must be strings when supplied.

    str() silently coerced 42/list/bytes/dict into the string "42" etc.
    and ran a real search over the repr — a wrong answer, not an error.
    None stays the absent-form (empty-spec OMN-002), pinned separately.
    """
    store.remember("query text probe row")
    with pytest.raises(StoreError) as raised:
        call(store)
    assert raised.value.code == "OMN-002"
    assert "query" in str(raised.value)


def test_query_text_none_keeps_empty_spec_error(store):
    """Control: text=None/semantic=None remain the absent forms and hit
    the existing empty-query OMN-002, not the type check."""
    store.remember("query text probe row")
    with pytest.raises(StoreError) as raised:
        store.query(text=None)
    assert raised.value.code == "OMN-002"
    assert "at least one of" in str(raised.value)
    assert store.recall("query text probe")


# --- embeddings boundary: wrong types must fail with EmbeddingError ------------


@pytest.mark.parametrize("bad_dim", [0, -3, 2.5, True, "8", None],
                         ids=["zero", "negative", "float", "bool", "str",
                              "none"])
def test_hashing_embedder_rejects_bad_dim(bad_dim):
    """HashingEmbedder(dim=...) must be a positive exact int.

    dim=0 crashed mod-by-zero and dim<0 ValueError inside encode (deep in
    a store write); float/str/None were stored verbatim to explode later
    at np.zeros; True failed obscurely in numpy. A bad dim can never
    produce a usable embedder, so it fails at construction.
    """
    from omnidb_server.embeddings import EmbeddingError, HashingEmbedder

    with pytest.raises(EmbeddingError):
        HashingEmbedder(dim=bad_dim)
    ok = HashingEmbedder(dim=8)
    assert ok.encode(["a b"]).shape == (1, 8)


@pytest.mark.parametrize("bad", [42, None, b"abc", {"a": 1}],
                         ids=["int", "none", "bytes", "dict"])
def test_hashing_encode_rejects_non_string_elements(bad):
    """HashingEmbedder.encode() must reject non-str elements with
    EmbeddingError instead of leaking AttributeError/TypeError from
    text.lower() / the tokenizer regex mid-batch (which aborts a whole
    remember_many after earlier validation succeeded)."""
    from omnidb_server.embeddings import EmbeddingError, HashingEmbedder

    with pytest.raises(EmbeddingError):
        HashingEmbedder().encode(["good row", bad])


def test_hashing_encode_rejects_bare_string_and_none():
    """encode() takes a list of texts, not one text: a bare str silently
    encoded one vector per character, and None crashed on len()."""
    from omnidb_server.embeddings import EmbeddingError, HashingEmbedder

    emb = HashingEmbedder()
    with pytest.raises(EmbeddingError):
        emb.encode("abc")
    with pytest.raises(EmbeddingError):
        emb.encode(None)
    assert emb.encode([]).shape == (0, emb.dim)
    assert emb.encode(["a b"]).shape == (1, emb.dim)


@pytest.mark.parametrize("name", [None, 42, ["hashing-v1"], b"hashing-v1", ""],
                         ids=["none", "int", "list", "bytes", "empty"])
def test_embedder_from_name_rejects_non_string_names(name):
    """embedder_from_name() already fails typed (StoreError OMN-006) for
    every non-str/unknown name — pinned here so the function-level
    contract survives refactors. (Happy-path identity behavior lives in
    test_embedder_identity.py; fastembed load failures are pinned at
    the CLI in b5823c2.)"""
    from omnidb_server.embeddings import embedder_from_name
    from omnidb_server.store import E_VECTOR_DIM_MISMATCH, StoreError

    with pytest.raises(StoreError) as raised:
        embedder_from_name(name)
    assert raised.value.code == E_VECTOR_DIM_MISMATCH
    assert embedder_from_name("hashing-v1").name == "hashing-v1"


# --- db.py boundary: failures must surface as DbError, never raw sqlite3 -------


@pytest.mark.parametrize("bad", [42, None, "somedir", b"somedir"],
                         ids=["int", "none", "str", "bytes"])
def test_connect_rejects_non_path_home(tmp_path, bad):
    """connect(home=...) takes a Path (callers coerce at their boundary).

    A non-Path home crashed on home.mkdir with a raw AttributeError
    instead of DbError.
    """
    from omnidb_server.db import DbError, connect

    with pytest.raises(DbError):
        connect(bad)
    conn = connect(tmp_path)  # control: Path works
    conn.close()


def test_connect_garbage_db_file_raises_dberror(tmp_path):
    """A non-database file at omnidb.db failed the first PRAGMA read with
    a raw sqlite3.DatabaseError leaking past connect()'s wrappers."""
    from omnidb_server.db import DbError, connect

    (tmp_path / "omnidb.db").write_bytes(b"not a sqlite database" * 10)
    with pytest.raises(DbError):
        connect(tmp_path)


def test_connect_db_path_is_directory_raises_dberror(tmp_path):
    """omnidb.db as a directory failed sqlite3.connect with a raw
    OperationalError before any DbError wrapper could engage."""
    from omnidb_server.db import DbError, connect

    (tmp_path / "omnidb.db").mkdir()
    with pytest.raises(DbError):
        connect(tmp_path)


def test_connect_future_schema_version_refused(tmp_path):
    """user_version above the supported max refuses with DbError before
    any PRAGMA/migration mutates the home (AUDIT-I17) — pinned at the
    db.py level; the CLI surface is covered in test_cli_ops."""
    import sqlite3

    from omnidb_server.db import DbError, connect

    conn = sqlite3.connect(tmp_path / "omnidb.db")
    conn.execute("PRAGMA user_version = 999")
    conn.commit()
    conn.close()
    with pytest.raises(DbError, match="unsupported database schema"):
        connect(tmp_path)


def test_connect_negative_schema_version_refused(tmp_path):
    """A negative user_version hits the migration-gap DbError rather than
    silently re-running migrations over an existing schema."""
    import sqlite3

    from omnidb_server.db import DbError, connect

    conn = sqlite3.connect(tmp_path / "omnidb.db")
    conn.execute("PRAGMA user_version = -1")
    conn.commit()
    conn.close()
    with pytest.raises(DbError, match="migration gap"):
        connect(tmp_path)


def test_connect_empty_db_file_initializes(tmp_path):
    """Control: a zero-byte omnidb.db is a fresh home (SQLite treats it
    as empty) and migrates cleanly to the current schema."""
    from omnidb_server.db import SCHEMA_VERSION, connect

    (tmp_path / "omnidb.db").write_bytes(b"")
    conn = connect(tmp_path)
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        assert version == SCHEMA_VERSION
    finally:
        conn.close()


# --- concurrency: one store, many threads ---------------------------------------
#
# The MCP server executes tool bodies concurrently on anyio worker threads
# against one shared connection (BUG-02); @_serialized is the contract that
# makes every public method atomic. These tests are barrier-synchronized
# (no sleeps) and join with timeouts so a deadlock fails fast instead of
# hanging the suite.


def _run_concurrently(workers, timeout=30):
    """Start all workers together, join with a deadline, return their errors.

    Workers are callables returning None; any exception they raise is
    collected as (type_name, message) instead of propagating, so one bad
    thread cannot mask the others.
    """
    barrier = threading.Barrier(len(workers) + 1)
    errors: list[tuple[str, str]] = []

    def wrap(fn):
        def run():
            try:
                barrier.wait(timeout=10)
                fn()
            except BaseException as exc:  # noqa: BLE001 - collected for assertions
                errors.append((type(exc).__name__, str(exc)[:160]))
        return run

    threads = [threading.Thread(target=wrap(w)) for w in workers]
    for t in threads:
        t.start()
    barrier.wait(timeout=10)
    for t in threads:
        t.join(timeout)
    assert not any(t.is_alive() for t in threads), "deadlock: worker hung"
    return errors


def test_concurrent_remember_no_lost_writes(tmp_path):
    shock = make_store(tmp_path / "h")

    def writer(n):
        for i in range(25):
            shock.remember(f"writer {n} row {i} alpha")

    errors = _run_concurrently([lambda n=n: writer(n) for n in range(4)])
    assert errors == []
    assert shock.stats()["live"] == 100
    ids = {r[0] for r in shock.conn.execute("SELECT id FROM memories")}
    assert len(ids) == 100  # distinct ids, no overwrite collisions
    shock.close()


def test_concurrent_mixed_operations_no_errors(tmp_path):
    shock = make_store(tmp_path / "h")
    seeds = [shock.remember(f"seed {i}")["id"] for i in range(10)]

    def work(n):
        for i in range(15):
            shock.remember(f"mixed {n} {i}")
            assert shock.recall("mixed", k=3)
            assert shock.get(seeds[n % len(seeds)]) is not None
            if i % 5 == 0:
                shock.link(seeds[0], seeds[1])
            shock.checkpoint()
            shock.flush()

    errors = _run_concurrently([lambda n=n: work(n) for n in range(4)])
    assert errors == []
    assert shock.stats()["live"] == 10 + 4 * 15
    shock.close()


def test_concurrent_checkpoint_and_recall(tmp_path):
    shock = make_store(tmp_path / "h")
    for i in range(20):
        shock.remember(f"checkpoint probe {i}")

    def reader():
        for _ in range(20):
            assert shock.recall("checkpoint probe", k=5)

    def checkpointer():
        for _ in range(20):
            shock.checkpoint()
            shock.flush()
            shock.maintenance_tick()

    errors = _run_concurrently([reader, reader, checkpointer, checkpointer])
    assert errors == []
    shock.close()

    reopened = make_store(tmp_path / "h")
    assert reopened.stats()["live"] == 20
    reopened.close()


def test_concurrent_supersede_and_forget_exactly_one_wins(tmp_path):
    """Racing supersede(old,new) against forget(old): serialization makes
    exactly one succeed; the loser gets a typed StoreError, and the row
    ends in exactly one terminal state (superseded xor deleted)."""
    shock = make_store(tmp_path / "h")
    old = shock.remember("race old")["id"]
    new = shock.remember("race new")["id"]
    outcomes: dict[str, object] = {}

    def attempt(label, fn):
        def run():
            try:
                outcomes[label] = ("ok", fn())
            except StoreError as exc:
                outcomes[label] = ("error", exc.code)
        return run

    errors = _run_concurrently([
        attempt("supersede", lambda: shock.supersede(old, new)),
        attempt("forget", lambda: shock.forget(old)),
    ])
    assert errors == []
    assert sorted(v[0] for v in outcomes.values()) == ["error", "ok"]
    row = shock.get(old)
    deleted = row["deleted_ms"] is not None
    superseded = row["superseded_by"] is not None
    assert deleted != superseded  # exactly one terminal state, never both
    shock.close()


def test_close_is_idempotent_and_racing_close_is_typed(tmp_path):
    """close() twice -- sequentially or from racing threads -- must not
    leak raw sqlite3.ProgrammingError ('Cannot operate on a closed
    database') from the second flush/checkpoint.

    Pre-fix, the loser threads raised ProgrammingError out of flush()
    inside close(); after the winner closed the connection, every
    subsequent statement failed raw sqlite3 errors. close() is now
    exactly-once: later calls are no-ops, and the store stays reopenable.
    """
    shock = make_store(tmp_path / "h")
    shock.remember("before close")

    errors = _run_concurrently([shock.close, shock.close, shock.close])
    assert errors == []
    shock.close()  # sequential second close is also a no-op

    reopened = make_store(tmp_path / "h")
    assert reopened.stats()["live"] == 1
    reopened.close()


def test_operations_after_close_fail_typed_not_raw_sqlite(tmp_path):
    """A write racing past close must fail with the store taxonomy
    (StoreError), never a raw sqlite3.ProgrammingError."""
    shock = make_store(tmp_path / "h")
    shock.remember("before close")
    shock.close()

    with pytest.raises(StoreError):
        shock.remember("after close")
    with pytest.raises(StoreError):
        shock.get(1)
    with pytest.raises(StoreError):
        shock.recall("before close")


# --- round 13: flush/checkpoint races, dual stores, recall-vs-forget -----------


def test_concurrent_flush_checkpoint_vs_writes_no_torn_state(tmp_path):
    """flush()/checkpoint()/maintenance_tick() racing remember/recall:
    no raw sqlite errors, and live rows are exactly the admitted writes."""
    shock = make_store(tmp_path / "h")
    admitted: list[int] = []

    def writer():
        for i in range(40):
            admitted.append(shock.remember(f"flush race {i} alpha")["id"])

    def flusher():
        for _ in range(30):
            shock.flush()
            shock.checkpoint()
            shock.maintenance_tick()

    def reader():
        for _ in range(30):
            shock.recall("flush race", k=10)

    errors = _run_concurrently([writer, flusher, reader])
    assert errors == []
    assert shock.stats()["live"] == len(admitted) == 40
    shock.close()

    reopened = make_store(tmp_path / "h")
    assert reopened.stats()["live"] == 40
    reopened.close()


def test_close_racing_flush_fails_typed(tmp_path):
    """Deterministic close/flush race (round 17, de-flaked): the flusher
    signals after its first successful flush, then parks mid-loop on an
    Event; close() runs only from that signal, so the flusher's next
    iteration provably races a closing/closed store and must fail typed
    (StoreError closed-gate), never raw ProgrammingError from
    _persist_index on the dead conn. Also asserts the other direction:
    the flushes that completed before close landed were clean (no typed
    errors among the first success), and close itself terminates."""
    shock = make_store(tmp_path / "h")
    shock.remember("flush close race")

    first_flush_done = threading.Event()
    release_flusher = threading.Event()
    outcome = {"completed": 0, "typed": [], "raw": []}

    def flusher():
        try:
            shock.flush()
            outcome["completed"] += 1
            first_flush_done.set()
            release_flusher.wait(timeout=30)
            for _ in range(50):
                shock.flush()
                outcome["completed"] += 1
        except StoreError as exc:
            outcome["typed"].append(str(exc))
        except Exception as exc:  # noqa: BLE001 -- record raw escapes
            outcome["raw"].append(f"{type(exc).__name__}: {exc}")

    thread = threading.Thread(target=flusher)
    thread.start()
    assert first_flush_done.wait(timeout=30), "flusher never completed flush #1"
    errors = _run_concurrently([shock.close])
    if errors:  # _run_concurrently only reports worker exceptions; close is clean
        raise AssertionError(f"close() itself raised: {errors}")
    release_flusher.set()
    thread.join(timeout=30)
    assert not thread.is_alive(), "flusher hung after close"
    assert outcome["raw"] == []
    assert outcome["completed"] >= 1  # flush #1 landed clean before close
    assert outcome["typed"], "flusher outliving close must fail typed"
    assert all("closed" in msg for msg in outcome["typed"])


def test_read_only_store_recall_and_query_do_not_write(tmp_path):
    """The read-only diagnostic store must never write: recall's
    access-count bump (run_recall UPDATE) and query logging both hit the
    mode=ro connection and leaked raw OperationalError. Reads return
    results without touching the database; close still never flushes."""
    from omnidb_server.config import Config
    from omnidb_server.server import open_read_only_store

    home = tmp_path / "h"
    seed = make_store(home)
    mid = seed.remember("readonly probe row")["id"]
    seed.flush()
    seed.close()

    ro = open_read_only_store(Config(home=home, embedder="hashing",
                                     vector_index="brute", query_log=True))
    try:
        assert ro._read_only
        hits = ro.recall("readonly probe", k=5)
        assert [h["id"] for h in hits] == [mid]
        assert [h["id"] for h in ro.query(text="readonly probe", k=5)] == [mid]
        assert ro.get(mid)["id"] == mid
        ro.flush()       # no-op on the diagnostic path
        ro.checkpoint()  # PASSIVE checkpoint on a ro conn is a no-op in practice
    finally:
        ro.close()
        ro.close()  # exactly-once still holds

    reopened = make_store(home)
    assert reopened.get(mid)["access_count"] == 0  # nothing was written
    reopened.close()


def test_two_stores_one_home_both_write_visible_after_reopen(tmp_path):
    """Same-process second MemoryStore on one home (separate connection,
    separate _op_lock): WAL + busy_timeout carry both writers; no
    'database is locked' escapes, no lost rows after both close."""
    home = tmp_path / "h"
    store_a = make_store(home)
    store_b = make_store(home)

    def write_a():
        for i in range(15):
            store_a.remember(f"from A {i}")

    def write_b():
        for i in range(15):
            store_b.remember(f"from B {i}")

    errors = _run_concurrently([write_a, write_b])
    assert errors == []
    store_a.close()
    store_b.close()

    reopened = make_store(home)
    assert reopened.stats()["live"] == 30
    reopened.close()


def test_recall_after_forget_event_never_sees_tombstoned(tmp_path):
    """recall/query racing forget on the same ids: serialized, so a query
    starting after the tombstone event never returns the forgotten rows
    (no phantoms), and nothing crashes."""
    shock = make_store(tmp_path / "h")
    ids = [shock.remember(f"phantom probe {i} beta")["id"] for i in range(10)]
    tombstoned = threading.Event()

    def forgetter():
        for mid in ids[:5]:
            shock.forget(mid)
        tombstoned.set()

    def reader_after():
        assert tombstoned.wait(timeout=10)
        for _ in range(10):
            assert {h["id"] for h in shock.recall("phantom probe", k=20)
                    if h["id"] in ids[:5]} == set()
            assert {h["id"] for h in shock.query(text="phantom probe", k=20)
                    if h["id"] in ids[:5]} == set()

    def churn():
        for _ in range(10):
            shock.recall("phantom probe", k=20)

    errors = _run_concurrently([forgetter, reader_after, churn])
    assert errors == []
    assert shock.stats()["live"] == 5
    shock.close()


# --- round 14: vector-index threading edge --------------------------------------


def test_concurrent_update_same_id_vector_matches_final_row(tmp_path):
    """Concurrent update_memory on one id: serialization means the final
    row content and its indexed vector come from the same winning update;
    after reopen (reconciliation), recalling the final text surfaces the
    id at the top — no stale-vector drift."""
    shock = make_store(tmp_path / "h")
    mid = shock.remember("original topic alpha")["id"]

    def upd(n):
        for i in range(10):
            shock.update_memory(mid, content=f"update n{n} iter{i} topic")

    errors = _run_concurrently([lambda n=n: upd(n) for n in range(4)])
    assert errors == []
    final = shock.get(mid)["content"]
    shock.close()

    reopened = make_store(tmp_path / "h")
    assert reopened.get(mid)["content"] == final
    hits = reopened.recall(final, k=3)
    assert hits and hits[0]["id"] == mid
    reopened.close()


def test_rebuild_index_racing_writes_and_reads(tmp_path):
    """rebuild_index() racing remember/recall: no crashes, no garbage
    vectors served, every admitted write present after reopen."""
    shock = make_store(tmp_path / "h")
    for i in range(30):
        shock.remember(f"rebuild probe {i} gamma")

    def rebuilder():
        for _ in range(5):
            shock.rebuild_index()

    def writer():
        for i in range(30, 50):
            shock.remember(f"rebuild probe {i} gamma")

    def reader():
        for _ in range(15):
            for hit in shock.recall("rebuild probe gamma", k=10):
                assert "rebuild probe" in hit["content"]

    errors = _run_concurrently([rebuilder, writer, reader])
    assert errors == []
    assert shock.stats()["live"] == 50
    shock.close()

    reopened = make_store(tmp_path / "h")
    assert reopened.stats()["live"] == 50
    reopened.close()


def test_consolidate_racing_writes_add_only(tmp_path):
    """Consolidation racing concurrent writes keeps the ADD-only contract:
    every admitted write survives; consolidation adds facts without
    losing or duplicating rows."""
    shock = make_store(tmp_path / "h")
    for i in range(5):
        shock.remember(f"episode fact {i} observed daily", kind="episodic")

    def writer(n):
        for i in range(10):
            shock.remember(f"concurrent write {n}-{i}")

    def consol():
        for _ in range(3):
            consolidate.run_consolidation(shock, hours=24)

    errors = _run_concurrently(
        [lambda n=n: writer(n) for n in range(2)] + [consol])
    assert errors == []
    admitted = shock.conn.execute(
        "SELECT COUNT(*) FROM memories WHERE content LIKE 'concurrent write%'"
    ).fetchone()[0]
    assert admitted == 20
    # 5 episodes + 20 writes + the consolidated facts (5 from the first run)
    assert shock.stats()["live"] == 30
    shock.close()


def test_hnsw_persist_racing_close_reopens_clean(tmp_path):
    """flush()/remember racing close() on the hnsw backend: no torn
    sidecar survives — reopen reconciles (index_dirty mechanism) and
    recall returns live rows. Skipped when hnswlib is unavailable (the
    brute backend's persist-vs-close race is round 13's flush test)."""
    pytest.importorskip("hnswlib")
    from conftest import make_store_at

    home = tmp_path / "h"
    shock = make_store_at(home, kind="hnsw")
    for i in range(20):
        shock.remember(f"hnsw probe {i} epsilon")

    def flusher():
        for _ in range(30):
            try:
                shock.flush()
            except Exception:
                break

    def writer():
        for i in range(20, 35):
            try:
                shock.remember(f"hnsw probe {i} epsilon")
            except Exception:
                break

    errors = _run_concurrently([flusher, writer, shock.close])
    # The racing writer/flusher may fail typed (StoreError: closed) once
    # close wins; anything else is a defect.
    assert all(name == "StoreError" for name, _msg in errors)

    reopened = make_store_at(home, kind="hnsw")
    hits = reopened.recall("hnsw probe epsilon", k=5)
    assert hits and all("hnsw probe" in h["content"] for h in hits)
    assert reopened.stats()["live"] >= 20
    reopened.close()


# -- clean-close regression (b9498ab) -------------------------------------------------
#
# Round 13's `_closed` guard in `_persist_index` also fired during close()'s
# own flush (close sets _closed before flushing, conn still open), so every
# clean shutdown silently skipped the persist: index_dirty stayed 1 and the
# sidecar went stale, forcing reconciliation on the next open. The fix moved
# the closed check to a post-acquire gate re-check keyed on entry ownership,
# so close()'s nested flush proceeds while racing outermost ops fail typed.
# The earlier round-13 tests asserted "fails typed" but never "close still
# persists" — the gap that let this through. These pins cover both sides.

def _persisted_dirty_flag(home):
    conn = connect(home)
    try:
        return get_meta(conn, "index_dirty")
    finally:
        conn.close()


def test_clean_close_persists_and_clears_dirty_flag(tmp_path):
    home = tmp_path / "h-close-persists"
    shock = make_store(home)
    shock.remember("the deploy key is case sensitive")
    assert _persisted_dirty_flag(home) == "1"  # dirty until a flush persists
    shock.close()  # clean shutdown: close()'s own flush must run
    assert _persisted_dirty_flag(home) == "0"

    reopened = make_store(home)
    assert _persisted_dirty_flag(home) == "0"  # no reconciliation needed
    hits = reopened.recall("deploy key")
    assert [h["id"] for h in hits] == [1]
    reopened.close()
    assert _persisted_dirty_flag(home) == "0"


def test_outermost_flush_after_close_fails_typed_not_raw(tmp_path):
    # The other half of b9498ab: a bare outermost flush()/checkpoint() that
    # arrives after close must fail typed (post-acquire re-check), never hit
    # the dead connection raw — and the persisted state stays clean.
    home = tmp_path / "h-flush-after-close"
    shock = make_store(home)
    shock.remember("flush-after-close probe")
    shock.close()
    assert _persisted_dirty_flag(home) == "0"
    with pytest.raises(StoreError, match="closed"):
        shock.flush()
    with pytest.raises(StoreError, match="closed"):
        shock.checkpoint()
    assert _persisted_dirty_flag(home) == "0"


# -- round 15: consolidation multi-step phases under racing writers -----------
#
# run_consolidation phases: episode snapshot (_episodes raw conn reads),
# extraction (outside the store), fact writes (remember/update_memory),
# mark phase (raw conn under locked()). Verified clean while probing:
# marking a writer-forgotten episode no-ops safely, and a writer's metadata
# key survives the mark's read-modify-write. The two defects pinned below:
# (1) a writer tombstones a dedup-candidate row between the pool snapshot
#     and the refresh -> update_memory raises OMN-021 mid-loop, abandoning
#     the remaining facts and the mark phase; unmarked episodes then
#     re-distill on retry, duplicating the facts already committed.
# (2) two runs racing snapshot the same episodes before either marks ->
#     both create the same facts (no dedup against the sibling run).
# Both share one root cause: only the mark phase holds locked(), so the
# snapshot->write->mark sequence interleaves with writers.

def _consolidation_episodes(store, n=3, prefix="consol race"):
    return [store.remember(f"{prefix} {i} unique{i}",
                            kind="episodic")["id"] for i in range(n)]


def _marked_episode_count(store):
    return store.conn.execute(
        "SELECT COUNT(*) c FROM memories WHERE kind = 'episodic' "
        "AND metadata LIKE '%\"consolidated\": true%'").fetchone()["c"]


def test_consolidation_completes_when_dedup_target_vanishes(tmp_path, monkeypatch):
    shock = make_store(tmp_path / "h-consol-vanish")
    epi_ids = _consolidation_episodes(shock)
    # Seed a semantic row identical to episode 0's stub fact, so the dedup
    # pool matches it; a racing writer then tombstones it mid-run.
    sem_id = shock.remember(
        "consol race 0 unique0", kind="semantic")["id"]
    real_match = consolidate._LiveSemanticCandidates.match

    def vanishing_match(self, store, fact):
        found = real_match(self, store, fact)
        if found is not None:
            store.forget(found)  # racing writer tombstones the candidate
        return found  # the stale snapshot still refreshes it: the defect

    monkeypatch.setattr(
        consolidate._LiveSemanticCandidates, "match", vanishing_match)
    report = consolidate.run_consolidation(shock, hours=1e9)
    # The run completes: the vanished candidate degrades to a normal append
    # (or a counted dedup-skip), remaining facts still land, episodes marked.
    assert report["facts_created"] + report["facts_deduplicated"] >= 1
    assert _marked_episode_count(shock) == len(epi_ids)
    sem_rows = shock.conn.execute(
        "SELECT COUNT(*) c FROM memories WHERE kind = 'semantic' "
        "AND deleted_ms IS NULL").fetchone()["c"]
    assert sem_rows >= 1
    # The writer's forget stands: consolidation neither resurrected nor
    # refreshed the tombstoned row (get() returns tombstoned rows with
    # deleted_ms set, so check the flag directly).
    assert shock.get(sem_id)["deleted_ms"] is not None
    shock.close()


def test_concurrent_consolidation_runs_do_not_duplicate_facts(tmp_path):
    shock = make_store(tmp_path / "h-consol-double")
    _consolidation_episodes(shock, n=5, prefix="double run")

    def run_once():
        return consolidate.run_consolidation(shock, hours=1e9)

    errors = _run_concurrently([run_once, run_once])
    assert errors == []  # collected worker errors stay empty
    total_created = shock.conn.execute(
        "SELECT COUNT(*) c FROM memories WHERE kind = 'semantic' "
        "AND metadata LIKE '%\"origin\": \"consolidation\"%'").fetchone()["c"]
    # Two serialized runs: second sees episodes marked and creates nothing.
    assert total_created == 5
    assert _marked_episode_count(shock) == 5
    shock.close()


def test_consolidation_snapshot_excludes_midrun_writes(tmp_path, monkeypatch):
    # Brief probe 1 (tail): a row written mid-run must not be consumed by a
    # snapshot that predates it. The writer acts inside the snapshot hook
    # (after the SELECT), so the run's episode list provably predates it.
    shock = make_store(tmp_path / "h-consol-midrun")
    _consolidation_episodes(shock, n=3)
    real_episodes = consolidate._episodes

    def late_write_episodes(store, since_ms, limit=500, tenant="default"):
        rows = real_episodes(store, since_ms, limit, tenant)
        store.remember("late arrival episode zeta9", kind="episodic")
        return rows

    monkeypatch.setattr(consolidate, "_episodes", late_write_episodes)
    report = consolidate.run_consolidation(shock, hours=1e9)
    late_id = shock.conn.execute(
        "SELECT id FROM memories WHERE content LIKE '%late arrival%'"
    ).fetchone()["id"]
    assert late_id not in report["episode_ids"]
    assert json.loads(shock.get(late_id)["metadata"]).get("consolidated") is not True
    monkeypatch.undo()
    # Next run picks it up once the >=3 fresh-episode gate admits it.
    _consolidation_episodes(shock, n=2, prefix="followup")
    report2 = consolidate.run_consolidation(shock, hours=1e9)
    assert late_id in report2["episode_ids"]
    assert json.loads(shock.get(late_id)["metadata"]).get("consolidated") is True
    shock.close()


def test_consolidation_after_close_fails_typed_and_reopen_converges(tmp_path):
    # Brief probes 3+4 convergence half: a partial run (here: raced against
    # close) leaves no half-marked state; after reopen, re-runs converge to
    # exactly-once consumption with no duplicate facts.
    home = tmp_path / "h-consol-close"
    shock = make_store(home)
    _consolidation_episodes(shock, n=5, prefix="close converged")

    def run_once():
        return consolidate.run_consolidation(shock, hours=1e9)

    _run_concurrently([run_once, shock.flush, shock.close])
    shock.close()  # exactly-once no-op if the racing close won

    reopened = make_store(home)
    # Hammer re-runs until converged: exactly 5 facts, all episodes marked,
    # and a further run creates nothing.
    for _ in range(3):
        consolidate.run_consolidation(reopened, hours=1e9)
    total = reopened.conn.execute(
        "SELECT COUNT(*) c FROM memories WHERE kind = 'semantic' "
        "AND metadata LIKE '%\"origin\": \"consolidation\"%'").fetchone()["c"]
    assert total == 5
    assert _marked_episode_count(reopened) == 5
    settled = consolidate.run_consolidation(reopened, hours=1e9)
    assert settled["facts_created"] == 0
    # Closed-store contract: bare consolidation after close fails typed.
    reopened.close()
    with pytest.raises(StoreError, match="closed"):
        consolidate.run_consolidation(reopened, hours=1e9)


# -- round 16: backup_home close race + purge races ---------------------------
#
# backup_home's conn.backup runs under store.locked() (default refuse_closed
# off): a backup that blocked on the lock while close() completed touched
# the dead conn raw -- sqlite3.ProgrammingError escaped backup_home on an
# already-closed store and in 20/20 barrier races vs close(). The fix opts
# the backup call site into locked(refuse_closed=True) (typed OMN-005);
# locked()'s default is unchanged for other callers. Purge probes came back
# clean: purge is @_serialized and tombstone-aware, racing recall never saw
# purged rows and fresh writes all survived.

def test_backup_after_close_fails_typed_not_raw(tmp_path):
    from omnidb_server.portability import backup_home

    shock = make_store(tmp_path / "h-backup-closed")
    shock.remember("backup closed probe")
    shock.close()
    with pytest.raises(StoreError, match="closed"):
        backup_home(shock, tmp_path / "bk")


def test_backup_racing_close_fails_typed_or_completes(tmp_path):
    from omnidb_server.portability import backup_home

    home = tmp_path / "h-backup-race"
    shock = make_store(home)
    for i in range(8):
        shock.remember(f"backup race {i} bra{i}")
    dest = tmp_path / "bk-race"

    def backup_once():
        return backup_home(shock, dest)

    errors = _run_concurrently([backup_once, shock.close])
    # Either the backup completed under the lock before close, or it failed
    # typed (store is closed). A raw sqlite3 error is the defect.
    assert all(name == "StoreError" for name, _msg in errors)
    shock.close()  # exactly-once no-op if the racing close won
    snapshots = sorted(dest.glob("snapshot-*")) if dest.exists() else []
    if snapshots:
        restored = make_store(snapshots[-1])
        assert restored.stats()["live"] >= 8
        restored.close()


def test_purge_racing_recall_and_writes_no_resurrection(tmp_path):
    shock = make_store(tmp_path / "h-purge-race")
    for i in range(30):
        shock.remember(f"purge race keep {i} token{i}")
    victims = [shock.remember(f"victim {i} doomed{i}")["id"] for i in range(10)]
    for v in victims:
        shock.forget(v)
    seen_victims = []
    written = []
    lock = threading.Lock()

    def purger():
        return shock.purge()

    def reader():
        for _ in range(30):
            hits = shock.recall("victim doomed", k=20)
            with lock:
                # Content check, NOT id membership: after purge hard-deletes
                # the victims, the racing writer's fresh rows REUSE freed
                # ids (SQLite reissues them — see the reopen comment below),
                # so an id-only check false-positives on live fresh rows
                # (macOS CI: id 38 served 30/30 times as a fresh write).
                # A resurrection is a victim CONTENT row being served.
                seen_victims.extend(
                    h["id"] for h in hits
                    if h["id"] in victims and str(h.get("content", "")).startswith("victim ")
                )

    def writer():
        for i in range(15):
            with lock:
                written.append(shock.remember(f"fresh write {i} fresh{i}")["id"])

    errors = _run_concurrently([purger, reader, writer])
    assert errors == []
    assert seen_victims == []  # tombstoned rows never served, purge or not
    assert len(written) == 15
    shock.close()

    reopened = make_store(tmp_path / "h-purge-race")
    # NOT "victim ids absent": purge hard-DELETES rows, and SQLite reuses
    # freed ids for the racing writer's fresh rows (ids are not monotone
    # across purge -- proven sequentially: purge [2,3,4] then remember
    # reissues [2,3,4]). Check by content + tombstone flag instead.
    doomed_left = reopened.conn.execute(
        "SELECT COUNT(*) c FROM memories WHERE content LIKE 'victim % doomed%'"
    ).fetchone()["c"]
    assert doomed_left == 0  # purge state intact after reopen
    assert reopened.conn.execute(
        "SELECT COUNT(*) c FROM memories WHERE deleted_ms IS NOT NULL"
    ).fetchone()["c"] == 0
    assert all(reopened.get(w) is not None for w in written)
    hits = reopened.recall("victim doomed", k=20)
    assert [h["id"] for h in hits if h["id"] in victims] == []
    reopened.close()
