"""Portability: JSONL export/import roundtrips preserve ids, fields and edges,
plus backup/re-embed identity-error surfaces."""

import json
import shutil
import sqlite3
from pathlib import Path

import pytest
from conftest import make_store

import omnidb_server.portability as portability
from omnidb_server import db as dbmod
from omnidb_server.db import get_meta
from omnidb_server.portability import backup_home, export_jsonl, import_jsonl, reembed_home
from omnidb_server.store import StoreError


def test_backup_snapshot_restores_and_reconciles_vectors(tmp_path):
    """AUDIT-I03 acceptance: every snapshot carries index_dirty=1, so a
    restore reconciles vectors from the rows even when the sidecar copy is
    torn or belongs to a different generation."""
    src = make_store(tmp_path / "src")
    a = src.remember("vector tuning guide")["id"]
    b = src.remember("hnsw ef search notes")["id"]
    src.flush()
    snap_root = tmp_path / "backups"
    report = backup_home(src, snap_root)
    src.close()

    snap = Path(report["dest"])
    conn = sqlite3.connect(snap / "omnidb.db")
    try:
        assert conn.execute(
            "SELECT value FROM meta WHERE key = 'index_dirty'").fetchone()[0] == "1"
    finally:
        conn.close()

    # simulate the torn/stale sidecar copy the backup docstring warns about
    (snap / "tenant-default.npz").unlink()

    restored = tmp_path / "restored"
    shutil.copytree(snap, restored)
    st = make_store(restored)
    try:
        assert st.stats()["live"] == 2
        vec = st.embedder.encode(["vector tuning guide"])[0]
        assert {h[0] for h in st.index.query(vec, 2, "default")} == {a, b}
        assert dbmod.get_meta(st.conn, "index_dirty") == "0"  # healed on open
    finally:
        st.close()


def _records(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_roundtrip_preserves_ids_fields_edges_and_recall(tmp_path):
    src = make_store(tmp_path / "src")
    ids = [
        src.remember("vector index tuning guide", metadata={"project": "apollo"})["id"],
        src.remember("rotate api keys quarterly", kind="procedural",
                     trigger_patterns=["^rotate\\b", "api key"])["id"],
        src.remember("standup notes monday", kind="episodic", agent_id="alpha",
                     created_ms=1_000, access_count=6)["id"],
    ]
    src.link(ids[0], ids[1], label="related")
    src.link(ids[1], ids[2], label="context")
    dump = tmp_path / "dump.jsonl"

    report = export_jsonl(src, dump)
    src.close()

    assert report["memories"] == 3
    assert report["edges"] == 2
    records = _records(dump)
    mem_records = [r for r in records if r["type"] == "memory"]
    edge_records = [r for r in records if r["type"] == "edge"]
    assert {r["id"] for r in mem_records} == set(ids)
    assert {(r["src"], r["dst"], r["label"]) for r in edge_records} == {
        (ids[0], ids[1], "related"),
        (ids[1], ids[2], "context"),
    }
    by_id = {r["id"]: r for r in mem_records}
    assert by_id[ids[0]]["metadata"] == {"project": "apollo"}
    assert by_id[ids[2]]["created_ms"] == 1_000
    assert by_id[ids[2]]["access_count"] == 6
    assert by_id[ids[2]]["agent_id"] == "alpha"
    assert by_id[ids[1]]["trigger_patterns"] == ["^rotate\\b", "api key"]

    dst = make_store(tmp_path / "dst")
    imported = import_jsonl(dst, dump)
    assert imported["memories"] == 3
    assert imported["edges"] == 2

    for mid in ids:
        row = dst.get(mid)
        assert row is not None
        assert row["kind"] == by_id[mid]["kind"]
        assert row["content"] == by_id[mid]["content"]
    assert dst.stats()["edges"] == 2
    hits = dst.recall("rotate api keys", k=5)
    assert any(h["id"] == ids[1] and h["metadata"].get("skill_trigger") for h in hits)

    src = make_store(tmp_path / "src")
    query = "vector index tuning"
    assert {h["id"] for h in src.recall(query, k=5)} == {h["id"] for h in dst.recall(query, k=5)}
    assert src.related(ids[1], max_hops=2) == dst.related(ids[1], max_hops=2)
    src.close()
    dst.close()


def test_export_skips_dead_rows_and_their_edges(tmp_path):
    src = make_store(tmp_path / "src")
    a = src.remember("kept alpha")["id"]
    b = src.remember("forgotten beta")["id"]
    c = src.remember("superseded gamma")["id"]
    d = src.remember("replacement delta")["id"]
    src.link(a, b, label="related")
    src.link(a, d, label="related")
    src.forget(b)
    src.supersede(c, d)
    dump = tmp_path / "dump.jsonl"

    report = export_jsonl(src, dump)
    src.close()

    assert report["memories"] == 2  # b soft-deleted, c superseded
    assert report["edges"] == 1  # the a->b edge dies with b
    assert {r["id"] for r in _records(dump) if r["type"] == "memory"} == {a, d}

    dst = make_store(tmp_path / "dst")
    import_jsonl(dst, dump)
    assert dst.stats()["live"] == 2
    assert dst.stats()["edges"] == 1
    # AUDIT-I14/I04: a gapped export preserves original IDs and edge endpoints.
    assert {r[0] for r in dst.conn.execute("SELECT id FROM memories")} == {a, d}
    assert dst.get(a)["content"] == "kept alpha"
    assert dst.get(d)["content"] == "replacement delta"
    assert dst.get(b) is None
    assert dst.get(c) is None
    assert {tuple(r) for r in dst.conn.execute("SELECT src, dst, label FROM edges")} == {
        (a, d, "related"),
    }
    memory_records = [r for r in _records(dump) if r["type"] == "memory"]
    assert not any(r["content"] == "forgotten beta" for r in memory_records)
    dst.close()


def test_import_twice_refuses_non_empty_home(tmp_path):
    src = make_store(tmp_path / "src")
    src.remember("only row")
    dump = tmp_path / "dump.jsonl"
    export_jsonl(src, dump)
    src.close()

    dst = make_store(tmp_path / "dst")
    import_jsonl(dst, dump)
    with pytest.raises(StoreError) as refused:
        import_jsonl(dst, dump)
    assert refused.value.code == "OMN-005"
    assert dst.stats()["live"] == 1  # the second attempt wrote nothing
    dst.close()


def test_malformed_export_validated_before_any_write(tmp_path):
    dump = tmp_path / "bad.jsonl"
    dump.write_text(
        '{"type":"memory","id":1,"content":"fine"}\n'
        '{"type":"memory","id":1,"content":"duplicate id"}\n',
        encoding="utf-8",
    )
    dst = make_store(tmp_path / "dst")
    with pytest.raises(StoreError) as bad:
        import_jsonl(dst, dump)
    assert bad.value.code == "OMN-005"
    assert dst.stats()["live"] == 0
    dst.close()


_GOOD_FIRST = {"type": "memory", "id": 1, "kind": "semantic",
               "content": "first row"}


@pytest.mark.parametrize("bad_line, needle", [
    ('{"type": "memory", "id": 2,', "line 2: invalid JSON"),
    (json.dumps({"type": "memory", "content": "no id"}),
     "line 2: memory record needs an id and string content"),
    (json.dumps({"type": "memory", "id": 2}),
     "line 2: memory record needs an id and string content"),
    (json.dumps({"type": "memory", "id": 2, "content": 42}),
     "line 2: memory record needs an id and string content"),
    (json.dumps({"type": "memory", "id": 2, "content": "x",
                 "kind": "bogus"}),
     "line 2: unknown kind"),
    (json.dumps({"type": "memory", "id": 2, "content": "x",
                 "metadata": ["not", "an", "object"]}),
     "line 2: metadata must be an object"),
    (json.dumps({"type": "memory", "id": 2, "content": "x",
                 "trigger_patterns": "not-a-list"}),
     "line 2: trigger_patterns must be a list"),
    (json.dumps({"type": "memory", "id": "two", "content": "x"}),
     "line 2: memory id must be an integer"),
    (json.dumps({"type": "memory", "id": "2", "content": "x"}),
     "line 2: memory id must be an integer"),
    (json.dumps({"type": "memory", "id": 2.5, "content": "x"}),
     "line 2: memory id must be an integer"),
    (json.dumps({"type": "memory", "id": True, "content": "x"}),
     "line 2: memory id must be an integer"),
    (json.dumps({"type": "widget", "id": 2, "content": "x"}),
     'line 2: record must carry "type": "memory" or "edge"'),
    (json.dumps({"id": 2, "content": "x"}),
     'line 2: record must carry "type": "memory" or "edge"'),
    ("[1, 2, 3]", 'line 2: record must carry "type": "memory" or "edge"'),
], ids=["invalid-json", "missing-id", "missing-content",
        "non-string-content", "unknown-kind", "non-object-metadata",
        "non-list-trigger-patterns", "non-numeric-id", "string-id",
        "float-id", "bool-id", "unknown-type", "missing-type",
        "non-object-line"])
def test_import_malformed_memory_line_rejected_before_any_write(
        tmp_path, bad_line, needle):
    dump = tmp_path / "bad.jsonl"
    dump.write_text(json.dumps(_GOOD_FIRST) + "\n" + bad_line + "\n",
                    encoding="utf-8")
    dst = make_store(tmp_path / "dst")
    with pytest.raises(StoreError) as raised:
        import_jsonl(dst, dump)
    assert needle in str(raised.value)
    assert raised.value.code == "OMN-002"
    # line 1 is valid, but validation precedes every write, so it lands nowhere
    assert dst.stats()["live"] == 0
    dst.close()


@pytest.mark.parametrize("bad_edge, needle", [
    ({"type": "edge", "src": 1, "dst": 2},
     "line 3: edge record needs src, dst and label"),
    ({"type": "edge", "src": 1, "label": "related"},
     "line 3: edge record needs src, dst and label"),
    ({"type": "edge", "src": "one", "dst": 2, "label": "related"},
     "line 3: edge endpoint must be an integer"),
    ({"type": "edge", "src": "1", "dst": 2, "label": "related"},
     "line 3: edge endpoint must be an integer"),
    ({"type": "edge", "src": 1, "dst": 2.5, "label": "related"},
     "line 3: edge endpoint must be an integer"),
    ({"type": "edge", "src": True, "dst": 2, "label": "related"},
     "line 3: edge endpoint must be an integer"),
], ids=["missing-label", "missing-dst", "non-numeric-src", "string-src",
        "float-dst", "bool-src"])
def test_import_malformed_edge_line_rejected_before_any_write(
        tmp_path, bad_edge, needle):
    dump = tmp_path / "bad.jsonl"
    second = {"type": "memory", "id": 2, "kind": "semantic",
              "content": "second row"}
    lines = [json.dumps(_GOOD_FIRST), json.dumps(second),
             json.dumps(bad_edge)]
    dump.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dst = make_store(tmp_path / "dst")
    with pytest.raises(StoreError) as raised:
        import_jsonl(dst, dump)
    assert needle in str(raised.value)
    assert raised.value.code == "OMN-002"
    assert dst.stats()["live"] == 0
    assert dst.stats()["edges"] == 0
    dst.close()


def test_import_missing_file_raises_not_found(tmp_path):
    dst = make_store(tmp_path / "dst")
    with pytest.raises(StoreError) as raised:
        import_jsonl(dst, tmp_path / "does-not-exist.jsonl")
    assert raised.value.code == "OMN-021"
    assert dst.stats()["live"] == 0
    dst.close()


@pytest.mark.parametrize("body", ["", "\n", "   \n\n\t\n"],
                         ids=["empty", "one-blank-line", "whitespace-only"])
def test_import_empty_or_blank_file_is_a_no_op(tmp_path, body):
    dump = tmp_path / "empty.jsonl"
    dump.write_text(body, encoding="utf-8")
    dst = make_store(tmp_path / "dst")
    result = import_jsonl(dst, dump)
    assert result == {"memories": 0, "edges": 0, "path": str(dump)}
    assert dst.stats()["live"] == 0
    dst.close()


def test_import_skips_blank_lines_between_records(tmp_path):
    second = {"type": "memory", "id": 2, "kind": "semantic",
              "content": "second row"}
    edge = {"type": "edge", "src": 1, "dst": 2, "label": "related"}
    lines = ["", json.dumps(_GOOD_FIRST), "   ", json.dumps(second),
             json.dumps(edge), ""]
    dump = tmp_path / "dump.jsonl"
    dump.write_text("\n".join(lines) + "\n", encoding="utf-8")
    dst = make_store(tmp_path / "dst")
    result = import_jsonl(dst, dump)
    assert result["memories"] == 2
    assert result["edges"] == 1
    assert dst.stats()["live"] == 2
    dst.close()


# --- reembed_home identity errors (portability.py _embedder_from_stored_name
# and the stored-name branches of reembed_home) -------------------------------

class _AltEmbedder:
    name = "alt-v1"
    dim = 8

    def encode(self, texts):
        import numpy as np
        return np.zeros((len(texts), self.dim), dtype=np.float32)


def _seeded_home(tmp_path):
    """A normal home with one row, closed, ready for a reembed attempt."""
    home = tmp_path / "home"
    st = make_store(home)
    st.remember("seed row for reembed")
    st.close()
    return home


def _set_embedder_meta(home, value):
    conn = dbmod.connect(home)
    try:
        if value is None:
            conn.execute("DELETE FROM meta WHERE key = 'embedder'")
        else:
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('embedder', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (value,))
        conn.commit()
    finally:
        conn.close()


def _assert_reembed_left_no_trace(home, *, expect_embedder):
    """A rejected reembed writes nothing: rows, identity and the migration
    marker are exactly as before, and no sidecar rebuild artifacts appear.
    (.lock is the lock's own file, taken before the identity branches run.)"""
    conn = dbmod.connect(home)
    try:
        assert get_meta(conn, "embedder") == expect_embedder
        assert get_meta(conn, "reembed_pending") is None
        assert conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 1
    finally:
        conn.close()
    stray = [p.name for p in home.iterdir()
             if "rebuild" in p.name or p.name.endswith(".tmp")]
    assert stray == []


def test_reembed_refuses_home_without_embedder_identity(tmp_path):
    """No meta.embedder (a home never opened normally): OMN-005, no writes."""
    home = _seeded_home(tmp_path)
    _set_embedder_meta(home, None)
    with pytest.raises(StoreError) as raised:
        reembed_home(home, _AltEmbedder(), assume_yes=True)
    assert raised.value.code == "OMN-005"
    assert "no embedder identity" in str(raised.value)
    _assert_reembed_left_no_trace(home, expect_embedder=None)


@pytest.mark.parametrize("stored", ["bogus-model", "fastembed:"],
                         ids=["unknown-name", "empty-fastembed-model"])
def test_reembed_refuses_unloadable_stored_embedder(tmp_path, stored):
    """_embedder_from_stored_name translates the loader's OMN-006 into a
    'cannot load; re-embedding is not possible' error naming the stored
    identity — and the refusal happens before any migration state exists."""
    home = _seeded_home(tmp_path)
    _set_embedder_meta(home, stored)
    with pytest.raises(StoreError) as raised:
        reembed_home(home, _AltEmbedder(), assume_yes=True)
    assert raised.value.code == "OMN-006"
    assert "cannot load; re-embedding is not possible" in str(raised.value)
    assert stored in str(raised.value)
    _assert_reembed_left_no_trace(home, expect_embedder=stored)


def test_reembed_refuses_when_loadable_name_differs_from_stored(tmp_path, monkeypatch):
    """Guard branch: if the loader returns an embedder whose name is not the
    stored identity, reembed refuses (OMN-005) rather than migrating from a
    different source than the home pins. Simulated by a loader that accepts
    the stored name but rebuilds a differently-named embedder."""
    home = _seeded_home(tmp_path)
    # make_store pins hashing-v1; leave the stored identity intact
    impostor = _AltEmbedder()  # name 'alt-v1' != stored 'hashing-v1'
    monkeypatch.setattr(portability, "_embedder_from_stored_name",
                        lambda name: impostor)
    with pytest.raises(StoreError) as raised:
        reembed_home(home, _AltEmbedder(), assume_yes=True)
    assert raised.value.code == "OMN-005"
    assert "!= loadable" in str(raised.value)
    _assert_reembed_left_no_trace(home, expect_embedder="hashing-v1")
