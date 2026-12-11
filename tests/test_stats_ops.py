"""Dashboard-free ops fields in `stats()` (loop tick 11).

Pins the new tenant-fenced activity summary: total physical rows, superseded
count, creation window, unconsolidated episodic backlog, entity-tagged rows,
and access totals -- plus the invariant that none of it moves when another
tenant writes.
"""
from __future__ import annotations

import json

import pytest
from conftest import make_store


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


def test_activity_summary_counts_and_window(store):
    now_ms = int(store.now_fn() * 1000)
    a = store.remember("Ada Lovelace presented the AnalyticalEngine notes",
                       kind="episodic", created_ms=now_ms - 2000,
                       access_count=3)["id"]
    b = store.remember("plain episode with no entities here",
                       kind="episodic", created_ms=now_ms - 1000,
                       access_count=0)["id"]
    c = store.remember("semantic fact about the cache",
                       kind="semantic", created_ms=now_ms - 500,
                       access_count=4)["id"]
    store.link(a, c, label="context")

    stats = store.stats()
    assert stats["total_rows"] == 3
    assert stats["superseded"] == 0
    activity = stats["activity"]
    assert activity["total_rows"] == 3
    assert activity["superseded"] == 0
    assert activity["oldest_created_ms"] == now_ms - 2000
    assert activity["newest_created_ms"] == now_ms - 500
    assert activity["unconsolidated_episodes"] == 2
    assert activity["entities_tagged_rows"] == 1  # only the Ada row
    assert activity["total_accesses"] == 7
    assert activity["most_accessed_count"] == 4

    # forget/supersede move the tombstone counters, never the activity total
    store.forget(b)
    store.supersede(c, a)
    stats = store.stats()
    assert stats["soft_deleted"] == 1
    assert stats["superseded"] == 1
    assert stats["activity"]["superseded"] == 1
    assert stats["activity"]["total_rows"] == 3
    assert stats["live"] == 1


def test_activity_is_tenant_fenced(store):
    acme = store.remember("Ada Lovelace in London", tenant="acme")["id"]
    store.remember("globex episode one", kind="episodic", tenant="globex")
    store.remember("globex episode two", kind="episodic", tenant="globex")

    acme_stats = store.stats(tenant="acme")
    assert acme_stats["activity"]["total_rows"] == 1
    assert acme_stats["activity"]["unconsolidated_episodes"] == 0
    assert acme_stats["activity"]["entities_tagged_rows"] == 1

    before = json.dumps(acme_stats["activity"], sort_keys=True)
    store.remember("globex episode three", kind="episodic", tenant="globex")
    after = store.stats(tenant="acme")["activity"]
    assert json.dumps(after, sort_keys=True) == before
    assert acme in {acme}


def test_empty_home_activity_is_zeroed(store):
    stats = store.stats()
    assert stats["total_rows"] == 0
    assert stats["superseded"] == 0
    activity = stats["activity"]
    assert activity["total_rows"] == 0
    assert activity["oldest_created_ms"] is None
    assert activity["newest_created_ms"] is None
    assert activity["unconsolidated_episodes"] == 0
    assert activity["entities_tagged_rows"] == 0
    assert activity["total_accesses"] == 0
    assert activity["most_accessed_count"] == 0


def test_consolidation_marks_backlog_consumed(store):
    from omnidb_server.consolidate import run_consolidation

    for i in range(3):
        store.remember(f"episode {i}: deploy pipeline tags releases",
                       kind="episodic")
    assert store.stats()["activity"]["unconsolidated_episodes"] == 3
    report = run_consolidation(store, hours=24)
    assert report["facts_created"] == 3
    assert store.stats()["activity"]["unconsolidated_episodes"] == 0
