"""briefing(): session briefing for an agent waking up cold.

memory-graph ships `briefing`; OmniDB's equivalent returns the most recent
live memories overall and per kind plus the most-accessed working set, all
tenant-fenced. Deterministic timestamps via remember(created_ms=...).
"""
from __future__ import annotations

import pytest
from conftest import make_store

T0 = 1_700_000_000_000


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


def _seed(st):
    e1 = st.remember("episodic one", kind="episodic", created_ms=T0)["id"]
    e2 = st.remember("episodic two", kind="episodic", created_ms=T0 + 100)["id"]
    s1 = st.remember("semantic one", kind="semantic", created_ms=T0 + 200)["id"]
    p1 = st.remember("procedural one", kind="procedural",
                     created_ms=T0 + 300)["id"]
    return e1, e2, s1, p1


def test_briefing_recent_is_newest_first(store):
    e1, e2, s1, p1 = _seed(store)
    b = store.briefing(limit=10)
    recent = [r["id"] for r in b["recent"]]
    assert recent == [p1, s1, e2, e1], recent


def test_briefing_by_kind_sections(store):
    e1, e2, s1, p1 = _seed(store)
    b = store.briefing(limit=10)
    assert [r["id"] for r in b["by_kind"]["episodic"]] == [e2, e1]
    assert [r["id"] for r in b["by_kind"]["semantic"]] == [s1]
    assert [r["id"] for r in b["by_kind"]["procedural"]] == [p1]


def test_briefing_kind_filter_narrows_sections(store):
    _seed(store)
    b = store.briefing(limit=10, kind="episodic")
    assert b["by_kind"]["semantic"] == []
    assert b["by_kind"]["procedural"] == []
    assert len(b["by_kind"]["episodic"]) == 2


def test_briefing_most_accessed_uses_access_count(store):
    e1, e2, s1, p1 = _seed(store)
    store.recall("episodic one", k=5)  # bump access counts
    store.recall("episodic one", k=5)
    b = store.briefing(limit=10)
    accessed = [r["access_count"] for r in b["most_accessed"]]
    assert accessed, "most_accessed must not be empty"
    assert accessed == sorted(accessed, reverse=True)


def test_briefing_is_tenant_fenced(store):
    _seed(store)
    mine = store.remember("acme only secret", kind="semantic",
                          created_ms=T0 + 999, tenant="acme")["id"]
    b_default = store.briefing(limit=50)
    all_ids = ([r["id"] for r in b_default["recent"]] +
               [r["id"] for rows in b_default["by_kind"].values() for r in rows] +
               [r["id"] for r in b_default["most_accessed"]])
    assert mine not in all_ids, "another tenant's row leaked into briefing"
    b_acme = store.briefing(limit=50, tenant="acme")
    assert mine in [r["id"] for r in b_acme["recent"]]


def test_briefing_excludes_soft_deleted(store):
    e1, e2, s1, p1 = _seed(store)
    store.forget(p1)
    b = store.briefing(limit=10)
    assert p1 not in [r["id"] for r in b["recent"]]
    assert b["by_kind"]["procedural"] == []


def test_briefing_limit_clamped(store):
    _seed(store)
    b = store.briefing(limit=10000)
    assert len(b["recent"]) <= 50
    b0 = store.briefing(limit=0)
    assert len(b0["recent"]) >= 1  # clamped up to 1, never empty-error
