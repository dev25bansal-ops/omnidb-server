"""Offline entity extraction: pure function + remember() integration.

The extractor is deterministic and dependency-free (Mem0's entity linking
without an LLM call). remember() attaches metadata["entities"] unless the
caller supplied their own or the config disables extraction. Note: `get`
returns the raw metadata JSON string (see _row_to_dict); parsing it is the
caller's job, exactly as for every other metadata key.
"""
from __future__ import annotations

import json

import pytest
from conftest import make_store

from omnidb_server.entities import extract_entities


def _metadata(store, memory_id) -> dict:
    return json.loads(store.get(memory_id)["metadata"])


def test_extracts_proper_noun_spans():
    out = extract_entities(
        "Ada Lovelace met Charles Babbage at the University of "
        "California, Berkeley.")
    assert "Ada Lovelace" in out
    assert "Charles Babbage" in out
    assert "University of California" in out


def test_extracts_camel_case_identifiers():
    out = extract_entities("The parseGraphData pipeline uses MemoryStore.")
    assert "parseGraphData" in out
    assert "MemoryStore" in out


def test_extracts_urls():
    out = extract_entities("See https://example.com/docs/page for details.")
    assert "https://example.com/docs/page" in out


def test_dedupes_case_insensitively_keeping_first_casing():
    out = extract_entities("Redis redis REDIS")
    assert [e.lower() for e in out].count("redis") == 1


def test_empty_and_lowercase_text_yield_nothing():
    assert extract_entities("") == []
    assert extract_entities("just some lowercase words here") == []


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


def test_remember_attaches_entities_to_metadata(store):
    row = store.remember(
        "Ada Lovelace presented the AnalyticalEngine notes in London")
    ents = _metadata(store, row["id"]).get("entities", [])
    assert "Ada Lovelace" in ents
    assert "AnalyticalEngine" in ents
    # fragments of a claimed span must not also surface as entities
    assert "Ada" not in ents


def test_caller_supplied_entities_win(store):
    row = store.remember("Ada Lovelace in London",
                         metadata={"entities": ["Custom Entity"]})
    assert _metadata(store, row["id"])["entities"] == ["Custom Entity"]


def test_extraction_can_be_disabled(store):
    store.cfg.extract_entities = False
    row = store.remember("Ada Lovelace in London")
    assert "entities" not in _metadata(store, row["id"])


def test_recall_can_filter_on_an_extracted_entity(store):
    """The recall half of the feature: entities saved by remember() must be
    matchable through query's filter_metadata (membership on the list)."""
    mine = store.remember("Ada Lovelace presented the AnalyticalEngine notes")
    store.remember("Grace Hopper compiled the first compiler")
    hits = store.query(
        text="notes compiler",
        filter_metadata={"entities": "Ada Lovelace"},
    )
    assert [h["id"] for h in hits] == [mine["id"]]
    # an entity nothing was tagged with matches nothing (filter_metadata
    # refines a text query; a bare filter with no text is rejected by design)
    assert store.query(text="notes compiler",
                       filter_metadata={"entities": "No Such Person"}) == []


# ---------------------------------------------------------------------------
# Boundary hardening (tick 47): extract_entities is called by remember()
# *after* validate_content, so production only ever hands it a str — but
# the function is public and its contract is "pure function of text".
# Non-str non-None now raises the store taxonomy instead of leaking a raw
# ``re`` TypeError; None keeps its falsy "no text" behaviour.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [123, 1.5, b"Ada Lovelace", ["Ada Lovelace"],
                                 {"text": "x"}, object(), True],
                         ids=["int", "float", "bytes", "list", "dict",
                              "object", "bool"])
def test_extract_entities_rejects_non_string(bad):
    from omnidb_server.store import E_TYPE, StoreError

    with pytest.raises(StoreError) as raised:
        extract_entities(bad)
    assert raised.value.code == E_TYPE


def test_extract_entities_none_is_empty():
    assert extract_entities(None) == []
