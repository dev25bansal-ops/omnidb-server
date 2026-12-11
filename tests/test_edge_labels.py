"""Named edge-label presets (labels.py): advisory vocabulary, not a schema.

Presets must be discoverable where agents already introspect (store.schema),
the default label must stay "related" (existing graphs depend on it), a
preset label must round-trip through link()/related(label=...), and a
non-preset custom label must keep working -- presets are convention, never
enforcement.
"""
from __future__ import annotations

import pytest
from conftest import make_store

from omnidb_server.labels import DEFAULT_LABEL, EDGE_LABEL_PRESETS


@pytest.fixture()
def store(tmp_path):
    st = make_store(tmp_path)
    try:
        yield st
    finally:
        st.close()


def test_default_label_is_still_related():
    assert DEFAULT_LABEL == "related"
    assert "related" in EDGE_LABEL_PRESETS


def test_schema_surfaces_presets_with_meanings(store):
    presets = store.schema()["edge_label_presets"]
    by_label = {p["label"]: p["meaning"] for p in presets}
    assert set(by_label) == set(EDGE_LABEL_PRESETS)
    assert all(isinstance(m, str) and m for m in by_label.values())


def test_preset_labels_are_lowercase_snake_case():
    # related(label=...) matches exactly, case included; a preset another
    # agent could not guess the casing of would be a silent miss.
    for label in EDGE_LABEL_PRESETS:
        assert label == label.lower() and " " not in label


def test_preset_label_roundtrips(store):
    a = store.remember("the build is broken")["id"]
    b = store.remember("applied the WAL fix")["id"]
    store.link(a, b, label="solves")
    hits = store.related(a, label="solves")
    assert [h["id"] for h in hits] == [b]
    # ... and does not leak into other labels' walks
    assert store.related(a, label="supports") == []


def test_custom_label_still_works(store):
    a = store.remember("auth service")["id"]
    b = store.remember("token verifier")["id"]
    store.link(a, b, label="my_custom_relation")
    hits = store.related(a, label="my_custom_relation")
    assert [h["id"] for h in hits] == [b]
