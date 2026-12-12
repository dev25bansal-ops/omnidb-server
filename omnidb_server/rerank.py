"""Pluggable reranker hook applied by store.recall (analysis §4.2).

Contract: a reranker is a callable (query, results) -> results. store.recall
re-sorts by (-score, id) after the hook returns, so a reranker whose ordering
is not derivable from "score" alone must encode its chosen order back into
each item's "score" (recency_first writes ordinal ranks). Custom strategies
plug in via @register("name") and are selected by name at recall time.

Output validation (tick 55): apply_reranker validates what the callable
returns before recall's re-sort touches it. A breached contract — None,
a non-list, non-dict entries, entries without a finite numeric "score"
or an "id", or the callable raising — refuses with StoreError(OMN-002)
naming the reranker (cause chained), the same taxonomy as the
unknown-name refusal. Wrong-length and duplicate output stay legal:
ordering is the hook's job, windowing is recall's.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable

from .store import E_TYPE, StoreError

Reranker = Callable[[str, list[dict]], list[dict]]

REGISTRY: dict[str, Reranker] = {}


def register(name: str) -> Callable[[Reranker], Reranker]:
    def wrap(fn: Reranker) -> Reranker:
        REGISTRY[name] = fn
        return fn

    return wrap


_TOKEN = re.compile(r"\w+")


def _tokens(text: str) -> set[str]:
    return set(_TOKEN.findall(str(text).lower()))


@register("none")
def _rerank_none(query: str, results: list[dict]) -> list[dict]:
    return results


def _row_score(item: object, reranker_name: str) -> float:
    """One result row's score as stored, refusing hostile shapes typed.

    The built-ins read score/recency/id directly; a row that is not a
    dict, lacks "id", or carries a non-finite/non-numeric "score" used
    to raise raw AttributeError/KeyError/TypeError/ValueError or
    propagate NaN into the ordering (tick 55).
    """
    if not isinstance(item, dict):
        raise StoreError(f"reranker '{reranker_name}' returned a non-dict result ({type(item).__name__})", E_TYPE)
    if "id" not in item:
        raise StoreError(f"reranker '{reranker_name}' returned a result without an 'id'", E_TYPE)
    if "score" not in item:
        # Recall's rows always carry score (the rerank contract is
        # ordering-by-score); a reranker that drops the key breached
        # it. Defaulting to 0.0 would silently re-rank the row last
        # instead of refusing (tick 55).
        raise StoreError(f"reranker '{reranker_name}' returned a result without a 'score'", E_TYPE)
    score = item["score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise StoreError(f"reranker '{reranker_name}' returned a result with a non-numeric 'score' ({score!r})", E_TYPE)
    if not math.isfinite(score):
        raise StoreError(f"reranker '{reranker_name}' returned a result with a non-finite 'score' ({score!r})", E_TYPE)
    return float(score)


@register("lexical_overlap")
def _rerank_lexical(query: str, results: list[dict]) -> list[dict]:
    query_tokens = _tokens(query)
    for item in results:
        score = _row_score(item, "lexical_overlap")
        overlap = len(query_tokens & _tokens(item.get("content", "")))
        item["score"] = score * (1.0 + overlap / max(1, len(query_tokens)))
    results.sort(key=lambda item: (-item["score"], item["id"]))
    return results


@register("recency_first")
def _rerank_recency(query: str, results: list[dict]) -> list[dict]:
    def _recency(item: object) -> float:
        _row_score(item, "recency_first")  # shape gate (score + id)
        recency = item.get("recency", 0.0)  # type: ignore[attr-defined]
        if isinstance(recency, bool) or not isinstance(recency, (int, float)):
            raise StoreError(
                f"reranker 'recency_first' returned a result with a non-numeric 'recency' ({recency!r})", E_TYPE
            )
        if not math.isfinite(recency):
            raise StoreError(
                f"reranker 'recency_first' returned a result with a non-finite 'recency' ({recency!r})", E_TYPE
            )
        return float(recency)  # type: ignore[attr-defined]

    ranked = sorted(
        results,
        key=lambda item: (
            -_recency(item),
            -_row_score(item, "recency_first"),
            item["id"],  # type: ignore[index]
        ),
    )
    # store.recall re-sorts by (-score, id) after this hook, so the chosen
    # order must be written back into "score" to survive it
    for position, item in enumerate(ranked):
        item["score"] = float(len(ranked) - position)
    return ranked


def _validate_rerank_output(name: str, out: object) -> list[dict]:
    """Shape-gate a reranker's return value (tick 55).

    Recall's re-sort reads "score" and "id" off every row; a breached
    contract used to surface there as raw AttributeError/TypeError/
    KeyError, or worse, NaN scores returned silently to the caller.
    Refuse here, typed, naming the reranker. Length and duplicates
    are NOT policed — they are the documented hook contract.
    """
    if not isinstance(out, list):
        raise StoreError(f"reranker '{name}' must return a list of results, got {type(out).__name__}", E_TYPE)
    for item in out:
        _row_score(item, name)
    return out


def apply_reranker(name: str, query: str, results: list[dict]) -> list[dict]:
    try:
        reranker = REGISTRY[name]
    except KeyError:
        # QA-02: typed like every other store-surface error, not a bare ValueError
        raise StoreError(f"unknown reranker '{name}'", E_TYPE) from None
    try:
        out = reranker(query, results)
    except StoreError:
        raise  # built-ins' own typed refusals pass through (tick 55)
    except Exception as exc:
        # A raising custom reranker is a contract breach at this seam,
        # not a programming error to leak raw through recall: chain it
        # under the typed refusal so the boundary stays structured.
        raise StoreError(f"reranker '{name}' failed: {exc}", E_TYPE) from exc
    return _validate_rerank_output(name, out)
