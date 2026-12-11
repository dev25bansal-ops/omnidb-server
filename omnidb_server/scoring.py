"""Pure scoring math for recall reranking — the tuning surface.

Kept dependency-free and total (no exceptions for any finite input) so it can
be property-tested directly and tuned without touching SQL or index code.
"""

from __future__ import annotations

import math
import re
from decimal import Decimal


def _finite_number(value: object, what: str) -> float:
    """Coerce to float, rejecting anything non-numeric or non-finite.

    ``float()`` alone leaked raw TypeError/ValueError/OverflowError for
    str/None/object/huge-int inputs, silently accepted numeric strings
    (``float("1.5")``), and — worst — propagated NaN/inf straight into the
    returned score, where it sorts unpredictably and round-trips through
    JSON as ``NaN`` (silent corruption, tc.47). Mirror
    ``store._require_finite_score``: bool is an int subclass and this
    codebase rejects it as a number everywhere; Decimal stays legitimate
    (``numbers.Real`` excludes it, so accept it explicitly).

    The StoreError import is lazy: scoring is imported by recall, which
    store imports lazily — a module-level import here would cycle
    (store imports recall, recall imports scoring). The taxonomy types
    themselves are plain constants, so this stays cheap enough to run
    once per call.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
        from .store import E_TYPE, StoreError

        raise StoreError(f"{what} must be a finite number", E_TYPE)
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:  # huge int -> inf float
        from .store import E_TYPE, StoreError

        raise StoreError(f"{what} must be a finite number", E_TYPE) from exc
    if not math.isfinite(number):
        from .store import E_TYPE, StoreError

        raise StoreError(f"{what} must be a finite number", E_TYPE)
    return number


def final_score(*, rrf: float, age_ms: float, access_count: int,
                half_life_ms: float, recency_weight: float = 0.15,
                freq_weight: float = 0.05) -> tuple[float, float, float]:
    """Combine fusion rank, recency decay, and log-frequency into one score.

    Returns (score, recency, frequency). Properties (property-tested):
    - finite for all finite inputs (clock skew clamped at zero age)
    - recency in [0, 1], non-increasing in age
    - score non-decreasing in access_count

    Non-numeric or non-finite inputs raise StoreError(OMN-002) via
    ``_finite_number`` — NaN/inf used to propagate silently into the
    score, and ``float()`` coercions leaked raw errors (tick 47).
    """
    rrf_f = _finite_number(rrf, "rrf")
    age = max(_finite_number(age_ms, "age_ms"), 0.0)
    half_life = max(_finite_number(half_life_ms, "half_life_ms"), 1e-3)
    accesses = max(_finite_number(access_count, "access_count"), 0.0)
    recency_w = _finite_number(recency_weight, "recency_weight")
    freq_w = _finite_number(freq_weight, "freq_weight")

    recency = math.exp(-age / half_life)
    frequency = math.log1p(accesses)
    score = rrf_f + recency_w * recency + freq_w * frequency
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

    ``None`` means "no query text" and returns False; any other non-str
    raises StoreError(OMN-002) — the ``re`` engine's raw TypeError must
    never surface at this boundary (tick 47).
    """
    if query is None:
        return False
    if not isinstance(query, str):
        from .store import E_TYPE, StoreError

        raise StoreError("query must be a string", E_TYPE)
    if not query:
        return False
    return _PRESENT_TENSE_RE.search(query) is not None


def temporal_term(age_ms: float, half_life_ms: float, weight: float,
                  *, present_tense: bool) -> float:
    """Extra score for a row under a present-tense query: weight * freshness.

    Zero unless the query is present-tense AND the configured weight is
    positive. Uses the same exponential decay as the recency term so the
    two halves of the temporal signal stay commensurate.

    The short-circuit runs *before* any coercion (pinned): a non-present
    query or a non-positive-castable weight returns 0.0 regardless of the
    other arguments. When the term is live, every input must be a finite
    number — NaN/inf and wrong types raise StoreError(OMN-002) via
    ``_finite_number``, matching ``final_score`` (tick 47). An infinite
    half-life is rejected here too, even though ``exp(0) == 1`` would make
    it harmless: strict finiteness is the house rule
    (``store._require_finite_score``), and silently accepting ``inf`` in
    one scoring function while rejecting it in the other is how the NaN
    propagation shipped.
    """
    if not present_tense:
        return 0.0
    weight_f = _finite_number(weight, "temporal weight")
    if weight_f <= 0:
        return 0.0
    age = max(_finite_number(age_ms, "age_ms"), 0.0)
    half_life = max(_finite_number(half_life_ms, "half_life_ms"), 1e-3)
    return weight_f * math.exp(-age / half_life)
