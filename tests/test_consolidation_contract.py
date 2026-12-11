"""Consolidation ADD-only contract (docs/consolidation-contract.md).

Pins: a run never deletes/supersedes rows; the dedup refresh merges
provenance metadata without dropping pre-existing keys; contradictory facts
coexist (resolution stays supersede()'s job).
"""
from __future__ import annotations

import json

import pytest
from conftest import make_store

from omnidb_server.consolidate import run_consolidation


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


def _all_rows(store):
    """(id, kind, content, deleted_ms, superseded_by) for every row."""
    return store.conn.execute(
        "SELECT id, kind, content, deleted_ms, superseded_by "
        "FROM memories ORDER BY id").fetchall()


def _meta(store, mid):
    return json.loads(store.get(mid)["metadata"])


def test_run_never_deletes_or_supersedes_any_row(store):
    keep = store.remember("hand-written fact that must survive",
                          metadata={"tag": "keep"})["id"]
    for i in range(3):
        store.remember(f"episode {i}: the deploy pipeline tags releases",
                       kind="episodic")
    before = {r[0]: tuple(r) for r in _all_rows(store)}

    report = run_consolidation(store, hours=24)
    assert report["facts_created"] == 3

    after = {r[0]: tuple(r) for r in _all_rows(store)}
    # no previously-existing row disappeared or gained a tombstone/superseder
    for mid, (kind, content, deleted_ms, superseded_by) in (
            (mid, (v[1], v[2], v[3], v[4])) for mid, v in before.items()):
        row = after[mid]
        assert row[3] is None and row[4] is None, f"row {mid} was retired"
        assert row[1] == kind
        if kind != "episodic":
            assert row[2] == content  # non-episode content untouched
    assert after[keep][2] == "hand-written fact that must survive"
    assert _meta(store, keep)["tag"] == "keep"


def test_dedup_refresh_merges_provenance_without_dropping_keys(store):
    semantic_id = store.remember(
        "deploy runbook: bump the version tag and cut the release branch",
        kind="semantic",
        metadata={"tag": "runbook", "entities": ["Deploy"]})["id"]
    for i in range(3):
        # verbatim wording: the offline stub copies episodes 1:1, so a
        # near-duplicate under the hashing embedder needs the same tokens
        # (a light rewording falls to ~0.85 cosine, below the 0.92 gate)
        store.remember(
            "deploy runbook: bump the version tag and cut the release branch",
            kind="episodic")

    report = run_consolidation(store, hours=24)
    assert report["facts_deduplicated"] == 3
    assert report["facts_created"] == 0

    meta = _meta(store, semantic_id)
    # pre-existing keys survive the merge ...
    assert meta["tag"] == "runbook"
    assert meta["entities"] == ["Deploy"]
    # ... and the refresh records provenance like a fresh append would
    assert meta["origin"] == "consolidation"
    assert "confidence" in meta
    assert meta["source_episodes"]
    # still exactly one semantic row: refreshed, not duplicated, not retired
    semantics = [r for r in _all_rows(store) if r[1] == "semantic"]
    assert [r[0] for r in semantics] == [semantic_id]
    assert semantics[0][3] is None and semantics[0][4] is None


def test_contradictory_facts_coexist_until_explicit_supersede(store):
    for text in (
            "the cache TTL is thirty seconds for session entries",
            "the cache TTL is five minutes for session entries"):
        for _ in range(3):
            store.remember(text, kind="episodic")
    report = run_consolidation(store, hours=24)
    assert report["facts_created"] >= 2

    semantics = [r for r in _all_rows(store) if r[1] == "semantic"]
    contents = {r[2] for r in semantics}
    assert any("thirty seconds" in c for c in contents)
    assert any("five minutes" in c for c in contents)
    assert all(r[4] is None for r in semantics)  # nothing auto-superseded
