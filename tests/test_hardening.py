
import pytest
from conftest import make_index, make_store

import omnidb_server.consolidate as consolidate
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
                 llm_base_url="http://llm.local/v1", llm_model="m")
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
