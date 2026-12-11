"""Offline entity extraction for remember() (Mem0's entity linking, no LLM).

`extract_entities` is a pure, deterministic function: capitalized multiword
proper-noun spans, camelCase identifiers, and absolute URLs, deduplicated
case-insensitively with first-seen casing preserved, capped. It is the
offline-safe default extractor -- no model download, no API key, no token
cost -- which is the niche OmniDB occupies against Mem0's LLM extraction.

`remember`/`remember_many` attach the result to row metadata as
`entities` (a JSON list) unless the caller supplied their own `entities`
or the store config disables extraction (`extract_entities=False`).
"""
from __future__ import annotations

import re

_MAX_ENTITIES = 32

# Multiword capitalized span: one or more Capitalized words (each starting
# with an uppercase letter, followed by at least one lowercase letter or a
# digit), optionally joined by a connector (of/the/and/for/de).
_CONNECTOR = r"(?:of|the|and|for|de)"
_WORD = r"[A-Z][a-zA-Z0-9']*[a-z]+[a-zA-Z0-9']*"
_SPAN = rf"{_WORD}(?:\s+{_CONNECTOR}\s+{_WORD}|\s+{_WORD})*"

_URL_RE = re.compile(r"https?://[^\s\"'<>()\[\]{}|]+")
_CAMEL_RE = re.compile(
    r"\b(?=[A-Za-z]*[a-z])[A-Za-z][A-Za-z0-9]*[A-Z][A-Za-z0-9]+\b")
_SPAN_RE = re.compile(rf"\b{_SPAN}\b")


def extract_entities(text: str) -> list[str]:
    """Surface entities from `text`: URLs, camelCase identifiers, and
    capitalized proper-noun spans (including connector-joined spans like
    "University of California"). Pure and deterministic; returns hits in
    first-seen order, deduplicated case-insensitively, first casing kept,
    capped at _MAX_ENTITIES.

    Priority order matters: URLs first (they contain capitalized path
    segments that must not also surface as proper nouns), then camelCase
    identifiers, then multiword proper-noun spans, and only then single
    capitalized words that do not overlap any already-claimed span --
    otherwise "Ada Lovelace" would also surface as bare "Ada"/"Lovelace"
    fragments. Single-letter and all-short tokens never match.

    ``None`` means "no text" and returns ``[]``; any other non-str raises
    StoreError(OMN-002) instead of leaking the ``re`` engine's raw
    TypeError. Production only ever passes validated content (store calls
    this after ``validate_content``), so the gate is defense-in-depth for
    direct callers (tick 47).
    """
    if text is None:
        return []
    if not isinstance(text, str):
        from .store import E_TYPE, StoreError

        raise StoreError("text must be a string", E_TYPE)
    if not text:
        return []
    seen: dict[str, str] = {}
    found: list[str] = []
    claimed: list[tuple[int, int]] = []

    def add(candidate: str, span: tuple[int, int] | None = None) -> None:
        cleaned = candidate.strip().strip(".,;:!?\"'()[]{}")
        if len(cleaned) < 3:
            return
        if span is not None:
            start, end = span
            for a, b in claimed:
                if start < b and a < end:
                    return  # overlaps an already-claimed (higher-priority) span
            claimed.append(span)
        key = cleaned.lower()
        if key not in seen:
            seen[key] = cleaned
            found.append(cleaned)

    for m in _URL_RE.finditer(text):
        add(m.group(0), m.span())
    for m in _CAMEL_RE.finditer(text):
        add(m.group(0), m.span())
    # Multiword spans and singles are disjoint finditer hits when the regex
    # extends (the normal case): one multiword hit, no singles inside it.
    # Singles inside a multiword span still occur when a span starts
    # mid-name, so suppress those explicitly. NOTE: `add` checks overlap
    # against `claimed`, which here holds URL/camel spans only -- span hits
    # are added without pre-claiming, or every span would block itself.
    spans = list(_SPAN_RE.finditer(text))
    multi = [m for m in spans if " " in m.group(0)]
    single = [m for m in spans if " " not in m.group(0)]
    for m in multi:
        add(m.group(0), m.span())
    for m in single:
        if any(m.start() < mm.end() and mm.start() < m.end() for mm in multi):
            continue
        add(m.group(0), m.span())
    return found[:_MAX_ENTITIES]
