"""Pure scoring math for recall reranking — the tuning surface.

Kept dependency-free and total (no exceptions for any finite input) so it can
be property-tested directly and tuned without touching SQL or index code.
"""

from __future__ import annotations

import math
import re


def final_score(*, rrf: float, age_ms: float, access_count: int,
                half_life_ms: float, recency_weight: float = 0.15,
                freq_weight: float = 0.05) -> tuple[float, float, float]:
    """Combine fusion rank, recency decay, and log-frequency into one score.

    Returns (score, recency, frequency). Properties (property-tested):
    - finite for all finite inputs (clock skew clamped at zero age)
    - recency in [0, 1], non-increasing in age
    - score non-decreasing in access_count
    """
    age = max(float(age_ms), 0.0)
    half_life = max(float(half_life_ms), 1e-3)
    accesses = max(float(access_count), 0.0)

    recency = math.exp(-age / half_life)
    frequency = math.log1p(accesses)
    score = float(rrf) + recency_weight * recency + freq_weight * frequency
    return score, recency, frequency


# --- present-tense temporal boost (loop tick 10) ---------------------------
#
# The recency term above always applies, weighted by recency_weight, for
# every query. But some queries are *about* the present ("what is the
# current cache TTL?", "latest deployment status") and for those, a row
# written an hour ago should outrank an equally-relevant row written a year
# ago by more than the always-on recency weight allows. `temporal_boost`
# captures that: when the query carries an explicit present-tense signal,
# rows earn an extra term proportional to their freshness -- the same
# exp(-age/half_life) decay, scaled by `temporal_weight`.
#
# The signal is deliberately narrow (see `is_present_tense_query`): only
# words that unambiguously ask about *now* ("current", "latest", "now",
# "recent", "today", ...). Bare tense ("is", "does") is NOT a signal --
# most memory queries are present-tense grammatically and mean nothing
# temporal. A false positive costs a bounded reordering among near-equal
# rows; a false negative just falls back to today's behaviour exactly.
_PRESENT_TENSE_RE = re.compile(
    r"\b(?:current|currently|latest|most\s+recent(?:ly)?|recent(?:ly)?|"
    r"nowadays|today|tonight|this\s+(?:week|month|year|morning|afternoon|"
    r"evening)|up\s+to\s+date)\b"
    r"|\bnow\b(?=\s*[?!.,;:])"  # "now?" / "now." -- bare "now" mid-sentence is usually filler
    r"|\bright\s+now\b"
    r"|\bas\s+of\s+(?:now|today|this\s+(?:week|month|year))\b",
    re.IGNORECASE,
)


def is_present_tense_query(query: str) -> bool:
    """True when `query` explicitly asks about the present moment.

    Deterministic, dependency-free, purposely conservative: empty and
    non-temporal queries return False, which makes the temporal term exactly
    0.0 and the score identical to the pre-feature blend.
    """
    if not query:
        return False
    return _PRESENT_TENSE_RE.search(query) is not None


def temporal_term(age_ms: float, half_life_ms: float, weight: float,
                  *, present_tense: bool) -> float:
    """Extra score for a row under a present-tense query: weight * freshness.

    Zero unless the query is present-tense AND the configured weight is
    positive. Uses the same exponential decay as the recency term so the
    two halves of the temporal signal stay commensurate.
    """
    if not present_tense or weight <= 0:
        return 0.0
    age = max(float(age_ms), 0.0)
    half_life = max(float(half_life_ms), 1e-3)
    return float(weight) * math.exp(-age / half_life)
