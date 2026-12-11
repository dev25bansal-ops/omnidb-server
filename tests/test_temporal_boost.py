"""Present-tense temporal boost in recall scoring (loop tick 10).

The signal (scoring.is_present_tense_query) must be conservative: explicit
present-tense words only, never bare tense. The boost must be exactly zero
for non-present queries (scores identical to the pre-feature blend), zero
under corpus_mode, and enough to prefer the fresher of two equally-relevant
rows only when the query asks about the present.
"""
from __future__ import annotations

import pytest
from conftest import make_store

from omnidb_server.scoring import (
    final_score,
    is_present_tense_query,
    temporal_term,
)

DAY_MS = 86_400_000
HALF_LIFE_MS = 7 * DAY_MS  # the shipped default: 168h


@pytest.mark.parametrize("query", [
    "what is the current cache TTL?",
    "latest deployment status",
    "show recent changes",
    "what happened today?",
    "is the config up to date?",
    "as of now, what is the timeout?",
    "right now, who owns the service?",
    "most recent runbook please",
    "CURRENT STATUS",
])
def test_present_tense_signals_detected(query):
    assert is_present_tense_query(query) is True


@pytest.mark.parametrize("query", [
    "",
    "what is the cache TTL?",
    "deployment history last year",
    "how does the retry logic work?",
    "the now field of the payload",  # bare 'now' mid-sentence: filler, not signal
    "snow removal schedule",
    "known issues and workarounds",
])
def test_non_temporal_queries_are_not_signals(query):
    assert is_present_tense_query(query) is False


def test_temporal_term_zero_for_non_present_or_disabled():
    assert temporal_term(0, HALF_LIFE_MS, 0.10, present_tense=False) == 0.0
    assert temporal_term(0, HALF_LIFE_MS, 0.0, present_tense=True) == 0.0
    fresh = temporal_term(0, HALF_LIFE_MS, 0.10, present_tense=True)
    assert fresh == pytest.approx(0.10)
    stale = temporal_term(30 * DAY_MS, HALF_LIFE_MS, 0.10, present_tense=True)
    assert 0.0 < stale < fresh
    # exp decay (same convention as the recency term): one time-constant
    # old earns weight * e^-1, not weight/2
    import math

    assert temporal_term(HALF_LIFE_MS, HALF_LIFE_MS, 0.10,
                         present_tense=True) == pytest.approx(
                             0.10 * math.exp(-1.0))


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


def _two_rows(store):
    """Two near-identical rows, one fresh (now) and one 30 days old."""
    now_ms = int(store.now_fn() * 1000)
    old = store.remember("cache TTL for session entries is thirty seconds",
                         created_ms=now_ms - 30 * DAY_MS)["id"]
    new = store.remember("cache TTL for session entries is thirty seconds",
                         created_ms=now_ms)["id"]
    return old, new


def test_non_present_query_scores_unchanged_by_temporal_weight(store, tmp_path):
    old, new = _two_rows(store)
    # recall() bumps access_count, so capture the baseline the way a second
    # independent store would see it: same rows, temporal_weight=5.0 vs 0.0,
    # comparing score MINUS the frequency term recall itself perturbs.
    store.cfg.temporal_weight = 0.0
    plain = {h["id"]: h for h in store.recall("cache TTL session entries", k=2)}
    store.cfg.temporal_weight = 5.0  # absurd weight must not matter here
    boosted = {h["id"]: h for h in store.recall("cache TTL session entries", k=2)}
    for mid in (old, new):
        assert boosted[mid]["temporal"] == 0.0
        assert plain[mid]["temporal"] == 0.0
        # score decomposes identically; only access_count (hence frequency)
        # moved between the two calls because recall touches rows
        for h in (plain[mid], boosted[mid]):
            expected = (h["rrf"] + store.cfg.recency_weight * h["recency"]
                        + store.cfg.freq_weight * h["frequency"]
                        + h["temporal"])
            assert h["score"] == pytest.approx(expected, abs=2e-6)


def test_present_query_boosts_fresher_row(store):
    old, new = _two_rows(store)
    # neutralise the always-on recency term so ONLY the temporal term differs
    store.cfg.recency_weight = 0.0
    hits = store.recall("what is the current cache TTL?", k=2)
    by_id = {h["id"]: h for h in hits}
    assert by_id[new]["temporal"] > by_id[old]["temporal"] > 0.0
    assert by_id[new]["score"] > by_id[old]["score"]
    assert [h["id"] for h in hits][0] == new


def test_temporal_weight_zero_disables(store):
    _old, new = _two_rows(store)
    store.cfg.recency_weight = 0.0
    store.cfg.temporal_weight = 0.0
    hits = store.recall("what is the current cache TTL?", k=2)
    assert all(h["temporal"] == 0.0 for h in hits)
    assert new in {h["id"] for h in hits}


def test_corpus_mode_zeroes_temporal(store):
    _two_rows(store)
    store.cfg.corpus_mode = True
    hits = store.recall("what is the current cache TTL?", k=2)
    assert hits and all(h["temporal"] == 0.0 for h in hits)


def test_score_breakdown_is_consistent(store):
    _two_rows(store)
    hits = store.recall("what is the current cache TTL?", k=2)
    for h in hits:
        base, _, _ = final_score(
            rrf=h["rrf"], age_ms=0, access_count=h["access_count"],
            half_life_ms=HALF_LIFE_MS,
            recency_weight=store.cfg.recency_weight,
            freq_weight=store.cfg.freq_weight)
        # score == rrf + recency_w*recency + freq_w*frequency + temporal
        expected = (h["rrf"] + store.cfg.recency_weight * h["recency"]
                    + store.cfg.freq_weight * h["frequency"] + h["temporal"])
        assert h["score"] == pytest.approx(expected, abs=2e-6)
