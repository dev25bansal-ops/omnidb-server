"""Export/import parity corners (docs/export-import-parity.md).

Each test pins one documented non-preserving behaviour so the note stays
honest: edge timestamps reset to import time, last_accessed_ms does not
travel (access_count does), and vectors are rebuilt by the destination
embedder rather than carried in the file.
"""
from __future__ import annotations

import json

from conftest import make_store

from omnidb_server.portability import export_jsonl, import_jsonl


def _roundtrip(tmp_path, build):
    src = make_store(tmp_path / "src")
    built = build(src)
    src.flush()
    dump = tmp_path / "dump.jsonl"
    export_jsonl(src, dump)
    src.close()
    dst = make_store(tmp_path / "dst")
    import_jsonl(dst, dump)
    return src, dst, dump, built


def test_edge_timestamps_reset_to_import_time(tmp_path):
    captured: dict = {}

    def build(src):
        a = src.remember("alpha note")["id"]
        b = src.remember("beta note")["id"]
        src.link(a, b, label="related")
        captured["src_edge_ms"] = src.conn.execute(
            "SELECT created_ms FROM edges WHERE src = ? AND dst = ?",
            (a, b)).fetchone()[0]
        return a, b

    _, dst, _dump, (a, b) = _roundtrip(tmp_path, build)
    src_edge_ms = captured["src_edge_ms"]
    dst_edge_ms = dst.conn.execute(
        "SELECT created_ms FROM edges WHERE src = ? AND dst = ?",
        (a, b)).fetchone()[0]
    # ... the export record carries no timestamp at all ...
    records = [json.loads(line) for line in
               (tmp_path / "dump.jsonl").read_text(encoding="utf-8").splitlines()]
    edge_records = [r for r in records if r["type"] == "edge"]
    assert edge_records and "created_ms" not in edge_records[0]
    # ... and the import stamps its own time, which is >= the original edge's.
    assert dst_edge_ms >= src_edge_ms
    assert dst.related(a, label="related")
    dst.close()


def test_last_accessed_ms_does_not_travel_but_access_count_does(tmp_path):
    def build(src):
        mid = src.remember("frequently read note", access_count=7)["id"]
        src.recall("frequently read", k=1)  # stamps last_accessed_ms
        return mid

    _, dst, dump, mid = _roundtrip(tmp_path, build)
    records = [json.loads(line) for line in
               dump.read_text(encoding="utf-8").splitlines()]
    mem = next(r for r in records if r["type"] == "memory")
    # recall() in build() bumped the counter 7 -> 8 before export; what
    # matters is that the exported value is what import restores.
    exported_count = mem["access_count"]
    assert exported_count >= 7
    assert "last_accessed_ms" not in mem
    row = dst.get(mid)
    assert row["access_count"] == exported_count
    assert row["last_accessed_ms"] is None
    dst.close()


def test_import_rebuilds_vectors_under_destination_embedder(tmp_path):
    def build(src):
        return src.remember("semantic search showcase")["id"]

    _, dst, _dump, mid = _roundtrip(tmp_path, build)
    # the JSONL carries rows only; the vector exists because import encoded it
    hits = dst.recall("semantic search", k=1)
    assert [h["id"] for h in hits] == [mid]
    dst.close()
