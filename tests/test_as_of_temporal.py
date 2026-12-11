"""as_of temporal fence: rows created after the cutoff are invisible everywhere.

memory-graph (`as-of`) and Zep (present-time queries) have this; OmniDB now
does too. The fence must hold on every leg — recall (dense + lexical +
graph), the unified query, and related() walks (including through future
intermediate nodes) — because a post-filter would leak future rows into
ranking and traversal subtrees.

Timestamps are controlled via remember(created_ms=...) so the tests are
deterministic, not clock-dependent.
"""
from __future__ import annotations

import pytest
from conftest import make_store

T0 = 1_700_000_000_000  # fixed epoch-ms base


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


def _seeded(st):
    """old (T0) linked to mid (T0+1000) linked to far (T0+2000)."""
    old = st.remember("shared marker alpha", kind="episodic",
                      created_ms=T0)["id"]
    mid = st.remember("shared marker beta", kind="semantic",
                      created_ms=T0 + 1000,
                      links=[{"to": old, "label": "depends_on"}])["id"]
    far = st.remember("shared marker gamma", kind="semantic",
                      created_ms=T0 + 2000,
                      links=[{"to": mid, "label": "depends_on"}])["id"]
    return old, mid, far


def test_as_of_hides_future_rows_in_recall(store):
    old, mid, far = _seeded(store)
    hits = {r["id"] for r in store.recall("shared marker", k=10, as_of=T0 + 500)}
    assert hits == {old}, f"future rows leaked into recall: {hits}"
    hits_all = {r["id"] for r in store.recall("shared marker", k=10)}
    assert {old, mid, far} <= hits_all


def test_as_of_hides_future_rows_in_query(store):
    old, mid, far = _seeded(store)
    hits = {r["id"] for r in store.query(
        {"text": "shared marker", "as_of": T0 + 1500}, k=10)}
    assert hits == {old, mid}, f"future rows leaked into query: {hits}"


def test_as_of_is_inclusive_at_the_boundary(store):
    old, mid, far = _seeded(store)
    hits = {r["id"] for r in store.recall("shared marker", k=10, as_of=T0 + 1000)}
    assert mid in hits, "row created exactly at as_of must be visible"


def test_as_of_blocks_traversal_through_future_nodes(store):
    """related() must not walk *through* a future intermediate to reach an
    old node beyond it — a post-filter would still leak the subtree."""
    # old_target -- future_hop -- seed. Reaching old_target from seed must
    # pass through future_hop, so as_of before future_hop hides old_target.
    target = store.remember("goal node", created_ms=T0)["id"]
    hop = store.remember("future hop", created_ms=T0 + 5000,
                         links=[{"to": target, "label": "next"}])["id"]
    seed = store.remember("start node", created_ms=T0,
                          links=[{"to": hop, "label": "next"}])["id"]

    visible = {r["id"] for r in store.related(seed, max_hops=3, as_of=T0 + 1000)}
    assert target not in visible and hop not in visible, visible
    everything = {r["id"] for r in store.related(seed, max_hops=3)}
    assert {target, hop} <= everything


def test_as_of_applies_to_graph_only_query(store):
    old, mid, far = _seeded(store)
    hits = {r["id"] for r in store.query(
        {"graph_from": old, "as_of": T0 + 500}, k=10)}
    assert hits == set(), f"graph-only query leaked future nodes: {hits}"
    hits2 = {r["id"] for r in store.query({"graph_from": old}, k=10)}
    assert mid in hits2


def test_as_of_none_is_unchanged_behaviour(store):
    """Default (no as_of) must reproduce the pre-feature result exactly."""
    old, mid, far = _seeded(store)
    plain = [r["id"] for r in store.recall("shared marker", k=10)]
    fenced_far_future = [r["id"] for r in store.recall(
        "shared marker", k=10, as_of=T0 + 10**12)]
    assert plain == fenced_far_future
