"""Skill bundles (F-01) and query-log aggregation (F-02).

Also pins the adversarial-input boundary: traversal member names, duplicate
members, non-UTF8 members, hostile manifest names, partial-state on a
mid-bundle store failure, and export path handling (symlinks, directories,
unwritable parents). Expected throughout: structured OMN-* errors, no
writes outside the target, no partial bundle state on failure.
"""

import json
import time
import zipfile

import conftest
import pytest

from omnidb_server.skills import export_skill, import_skill, list_skills
from omnidb_server.store import E_CONSTRAINT, E_TYPE, StoreError


def _read_bundle(path):
    with zipfile.ZipFile(path) as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        lines = [json.loads(line) for line in zf.read("memories.jsonl").decode("utf-8").splitlines() if line.strip()]
    return manifest, lines


def test_export_import_roundtrip_preserves_triggers(tmp_path):
    st = conftest.make_store(tmp_path)
    try:
        st.remember("deploy checklist: build, test, tag, push", kind="procedural",
                    metadata={"skill": "release"}, trigger_patterns=["deploy", "release"])
        st.remember("release cadence is every other Tuesday", metadata={"skill": "release"})
        st.remember("unrelated episodic noise")
        bundle = tmp_path / "release.zip"
        exported = export_skill(st, "release", bundle)
        assert exported == {"name": "release", "memories": 2, "path": str(bundle)}

        manifest, lines = _read_bundle(bundle)
        assert manifest["name"] == "release"
        assert manifest["triggers"] == ["deploy", "release"]
        assert {line["kind"] for line in lines} == {"procedural", "semantic"}
        assert {line["metadata"]["skill"] for line in lines} == {"release"}

        other = conftest.make_store(tmp_path / "imported")
        try:
            result = import_skill(other, bundle)
            assert result == {"name": "release", "memories": 2, "triggers": 2}
            hits = other.recall("deploy checklist", k=5)
            assert hits and hits[0]["metadata"]["skill_trigger"] is True
            assert hits[0]["metadata"]["skill"] == "release"
            rows = other.conn.execute(
                "SELECT kind, metadata, trigger_patterns FROM memories "
                "WHERE kind = 'procedural'"
            ).fetchall()
            assert len(rows) == 1
            assert json.loads(rows[0]["trigger_patterns"]) == ["deploy", "release"]
        finally:
            other.close()
    finally:
        st.close()


def test_import_refuses_duplicate_skill_and_overwrite_replaces(tmp_path):
    st = conftest.make_store(tmp_path)
    try:
        st.remember("v1 procedure: run the smoke suite", kind="procedural",
                    metadata={"skill": "qa"}, trigger_patterns=["smoke"])
        bundle = tmp_path / "qa.zip"
        export_skill(st, "qa", bundle)
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle)
        assert exc.value.code == E_CONSTRAINT

        result = import_skill(st, bundle, overwrite=True)
        assert result["name"] == "qa" and result["memories"] == 1
        listed = list_skills(st)
        assert listed == [{"name": "qa", "memories": 1}]
        live = st.conn.execute(
            "SELECT COUNT(*) FROM memories WHERE deleted_ms IS NULL"
        ).fetchone()[0]
        assert live == 1
    finally:
        st.close()


def test_list_skills_groups_by_skill_and_ignores_untagged(tmp_path):
    st = conftest.make_store(tmp_path)
    try:
        st.remember("a one", metadata={"skill": "deploy"})
        st.remember("a two", metadata={"skill": "deploy"})
        st.remember("b one", metadata={"skill": "review"})
        st.remember("no skill at all")
        st.remember("deleted skill row", metadata={"skill": "deploy"})
        st.conn.execute("UPDATE memories SET deleted_ms = 123 WHERE content = 'deleted skill row'")
        st.conn.commit()
        st.remember("superseded skill row", metadata={"skill": "review"})
        superseded_id = st.conn.execute(
            "SELECT id FROM memories WHERE content = 'superseded skill row'"
        ).fetchone()[0]
        st.conn.execute(
            "UPDATE memories SET superseded_by = ? WHERE id = ?", (superseded_id, superseded_id)
        )
        st.conn.commit()
        listed = list_skills(st)
        assert listed == [{"name": "deploy", "memories": 2}, {"name": "review", "memories": 1}]
        st.remember("c one", metadata={"skill": "zebra"}, access_count=0)
        st.remember("c two", metadata={"skill": "zebra"})
        st.remember("c three", metadata={"skill": "zebra"})
        assert list_skills(st)[0] == {"name": "zebra", "memories": 3}
    finally:
        st.close()


def test_skill_reads_tolerate_metadata_that_is_not_an_object(tmp_path):
    """metadata is a JSON column, so a row can hold valid JSON that is not a
    dict - a list, a string, a number. list_skills already skips those; the
    _skill_rows read behind export/import called .get() on the parsed value
    unguarded, so a LIKE-matching non-object row raised AttributeError and took
    the whole export down instead of skipping one row."""
    st = conftest.make_store(tmp_path)
    try:
        st.remember("a real one", metadata={"skill": "deploy"})
        # valid JSON, not an object, and LIKE-matching the canonical
        # '"skill": "deploy"' form so the prefilter selects it
        st.conn.execute(
            'INSERT INTO memories (content, kind, metadata, tenant_id, created_ms) '
            "VALUES ('junk list', 'semantic', ?, 'default', 1)",
            (json.dumps(["skill", "deploy"]),),
        )
        st.conn.execute(
            'INSERT INTO memories (content, kind, metadata, tenant_id, created_ms) '
            "VALUES ('junk string', 'semantic', ?, 'default', 1)",
            ('"skill": "deploy"',),
        )
        st.conn.commit()

        # the two reads that share this shape must not raise
        assert list_skills(st) == [{"name": "deploy", "memories": 1}]
        bundle = tmp_path / "deploy.zip"
        result = export_skill(st, "deploy", bundle)
        assert result["name"] == "deploy" and result["memories"] == 1
    finally:
        st.close()


def test_import_rejects_bundle_missing_manifest(tmp_path):
    st = conftest.make_store(tmp_path)
    try:
        bundle = tmp_path / "broken.zip"
        with zipfile.ZipFile(bundle, "w") as zf:
            zf.writestr("memories.jsonl", '{"content": "orphan", "kind": "semantic", "metadata": {}}\n')
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle)
        assert exc.value.code == E_TYPE
        assert st.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    finally:
        st.close()


def test_import_rejects_bad_json_and_unknown_manifest_keys(tmp_path):
    st = conftest.make_store(tmp_path)
    try:
        bad_json = tmp_path / "badjson.zip"
        with zipfile.ZipFile(bad_json, "w") as zf:
            zf.writestr("manifest.json", "{not json")
            zf.writestr("memories.jsonl", "")
        with pytest.raises(StoreError) as exc:
            import_skill(st, bad_json)
        assert exc.value.code == E_TYPE

        unknown_keys = tmp_path / "unknownkeys.zip"
        with zipfile.ZipFile(unknown_keys, "w") as zf:
            zf.writestr("manifest.json", json.dumps({"name": "x", "bogus": 1}))
            zf.writestr("memories.jsonl", "")
        with pytest.raises(StoreError) as exc2:
            import_skill(st, unknown_keys)
        assert exc2.value.code == E_TYPE

        not_a_zip = tmp_path / "notazip.zip"
        not_a_zip.write_text("definitely not a zip")
        with pytest.raises(StoreError) as exc3:
            import_skill(st, not_a_zip)
        assert exc3.value.code == E_TYPE
    finally:
        st.close()


def _write_crafted_bundle(tmp_path, filename, manifest_text, memories_text):
    bundle = tmp_path / filename
    with zipfile.ZipFile(bundle, "w") as zf:
        zf.writestr("manifest.json", manifest_text)
        zf.writestr("memories.jsonl", memories_text)
    return bundle


def _memory_count(st):
    return st.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]


_VALID_LINE = '{"content": "a perfectly valid memory", "kind": "semantic", "metadata": {}}\n'


@pytest.mark.parametrize(
    "manifest,phrase",
    [
        ({"version": "1"}, "manifest.name"),  # missing name
        ({"name": ""}, "manifest.name"),  # empty name
        ({"name": "   "}, "manifest.name"),  # whitespace-only name
        ({"name": 42}, "manifest.name"),  # non-string name
        ({"name": "x", "version": 1}, "manifest.version"),  # non-string version
        ({"name": "x", "description": ["y"]}, "manifest.description"),
        ({"name": "x", "triggers": "deploy"}, "manifest.triggers"),  # not a list
        ({"name": "x", "triggers": ["ok", 7]}, "manifest.triggers"),  # non-string member
        ({"name": "x", "triggers": ["("]}, "manifest.triggers: invalid regex"),
    ],
    ids=[
        "missing-name",
        "empty-name",
        "blank-name",
        "nonstring-name",
        "nonstring-version",
        "nonstring-description",
        "triggers-not-a-list",
        "trigger-nonstring-member",
        "invalid-regex-trigger",
    ],
)
def test_import_rejects_invalid_manifest_fields(tmp_path, manifest, phrase):
    """skills.py _validate_manifest: a crafted manifest is rejected field by
    field, naming the offending field, before anything is remembered."""
    st = conftest.make_store(tmp_path)
    try:
        bundle = _write_crafted_bundle(tmp_path, "badmanifest.zip", json.dumps(manifest), _VALID_LINE)
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle)
        assert exc.value.code == E_TYPE
        assert phrase in str(exc.value)
        assert _memory_count(st) == 0
    finally:
        st.close()


def test_import_rejects_non_object_manifest(tmp_path):
    st = conftest.make_store(tmp_path)
    try:
        bundle = _write_crafted_bundle(tmp_path, "listmanifest.zip", '["name", "x"]', _VALID_LINE)
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle)
        assert exc.value.code == E_TYPE
        assert "manifest.json must be a JSON object" in str(exc.value)
        assert _memory_count(st) == 0
    finally:
        st.close()


@pytest.mark.parametrize(
    "memories_text,phrase",
    [
        # a valid first line must not be remembered either: every line is
        # validated before the first remember() call
        (_VALID_LINE + '{"content": "sneaky", "kind": "episodic", "metadata": {}}\n',
         "memories.jsonl line 2"),
        ('{"content": "a", "kind": "semantic", "metadata": ["not", "an", "object"]}\n',
         "memories.jsonl line 1: metadata must be an object"),
    ],
    ids=["episodic-kind-on-line-2", "non-object-metadata"],
)
def test_import_rejects_invalid_memory_lines(tmp_path, memories_text, phrase):
    """skills.py _parse_memory_lines: a bad memories.jsonl line rejects the
    whole bundle naming the line, and the store stays empty."""
    st = conftest.make_store(tmp_path)
    try:
        bundle = _write_crafted_bundle(
            tmp_path, "badlines.zip", json.dumps({"name": "x"}), memories_text
        )
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle)
        assert exc.value.code == E_TYPE
        assert phrase in str(exc.value)
        assert _memory_count(st) == 0
    finally:
        st.close()


def test_import_missing_file_is_not_found(tmp_path):
    st = conftest.make_store(tmp_path)
    try:
        with pytest.raises(StoreError) as exc:
            import_skill(st, tmp_path / "absent.zip")
        assert exc.value.code == "OMN-021"
    finally:
        st.close()


# --- adversarial bundle boundary -------------------------------------------
# import_skill reads exactly two named members by name and never extracts
# the archive, so traversal member names can only be ignored — pinned here
# so a future "extractall" refactor fails loudly. Manifest names are data
# (metadata["skill"]), never paths, so traversal-shaped names import as
# inert strings; the pin records that they cannot escape into the
# filesystem through any later use in this module (_skill_rows only ever
# compares them as strings).


def test_import_ignores_traversal_and_extra_members(tmp_path):
    st = conftest.make_store(tmp_path)
    try:
        bundle = tmp_path / "trav.zip"
        with zipfile.ZipFile(bundle, "w") as zf:
            zf.writestr("manifest.json", json.dumps({"name": "trav"}))
            zf.writestr("memories.jsonl", _VALID_LINE)
            zf.writestr("../evil.txt", "pwned")
            zf.writestr("/abs.txt", "pwned")
            zf.writestr("sub/../../evil2.txt", "pwned")
        result = import_skill(st, bundle)
        assert result["name"] == "trav"
        assert result["memories"] == 1
        assert not (tmp_path / "evil.txt").exists()
        assert not (tmp_path / "evil2.txt").exists()
    finally:
        st.close()


def test_import_duplicate_manifest_member_last_wins(tmp_path):
    """zipfile reads the last entry for a duplicated name; the bundle must
    import deterministically under that name rather than crash or pick
    the first."""
    import warnings

    st = conftest.make_store(tmp_path)
    try:
        bundle = tmp_path / "dup.zip"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with zipfile.ZipFile(bundle, "w") as zf:
                zf.writestr("manifest.json", json.dumps({"name": "first"}))
                zf.writestr("manifest.json", json.dumps({"name": "second"}))
                zf.writestr("memories.jsonl", _VALID_LINE)
        result = import_skill(st, bundle)
        assert result["name"] == "second"
    finally:
        st.close()


@pytest.mark.parametrize("member", ["Manifest.json", "manifest.json "])
def test_import_member_names_are_exact(tmp_path, member):
    st = conftest.make_store(tmp_path)
    try:
        bundle = tmp_path / "case.zip"
        with zipfile.ZipFile(bundle, "w") as zf:
            zf.writestr(member, json.dumps({"name": "c"}))
            zf.writestr("memories.jsonl", "")
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle)
        assert exc.value.code == E_TYPE
        assert "missing" in str(exc.value)
        assert _memory_count(st) == 0
    finally:
        st.close()


def test_import_non_utf8_memories_is_structured_error(tmp_path):
    """memories.jsonl is decoded outside the manifest's ValueError guard;
    a non-UTF8 member must still surface as OMN-002, not UnicodeDecodeError."""
    st = conftest.make_store(tmp_path)
    try:
        bundle = tmp_path / "nonutf8.zip"
        with zipfile.ZipFile(bundle, "w") as zf:
            zf.writestr("manifest.json", json.dumps({"name": "nu"}))
            zf.writestr("memories.jsonl", b"\xff\xfe not utf8")
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle)
        assert exc.value.code == E_TYPE
        assert "memories.jsonl" in str(exc.value)
        assert _memory_count(st) == 0
    finally:
        st.close()


@pytest.mark.parametrize("name", [
    "../../evil", "..\\..\\evil", "a/b", "a\\b", "skill\"quote",
    "semi;colon", "per%cent",
])
def test_import_hostile_skill_names_are_inert_data(tmp_path, name):
    st = conftest.make_store(tmp_path)
    try:
        bundle = _write_crafted_bundle(
            tmp_path, "hostile.zip", json.dumps({"name": name}), _VALID_LINE)
        result = import_skill(st, bundle)
        assert result["name"] == name
        assert result["memories"] == 1
        assert [s["name"] for s in list_skills(st)] == [name]
        assert not (tmp_path / "evil").exists()
    finally:
        st.close()


def test_import_mid_bundle_store_failure_writes_nothing(tmp_path):
    """Pre-validation: a store-level refusal on any line (oversized content
    passes bundle parsing but fails remember's cap) rejects the whole
    bundle BEFORE the first write — zero partial state."""
    st = conftest.make_store(tmp_path)
    try:
        oversized = json.dumps(
            {"content": "x" * 200_000, "kind": "semantic", "metadata": {}}) + "\n"
        bundle = _write_crafted_bundle(
            tmp_path, "partial.zip", json.dumps({"name": "partial"}),
            _VALID_LINE + _VALID_LINE + oversized)
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle)
        assert exc.value.code == E_CONSTRAINT
        assert _memory_count(st) == 0
    finally:
        st.close()


def test_import_bad_bundle_keeps_existing_skill_on_overwrite(tmp_path):
    """Pre-validation runs before the overwrite forget: a bad bundle must
    leave the existing skill rows untouched, not half-replaced."""
    st = conftest.make_store(tmp_path)
    try:
        st.remember("original release note", kind="semantic",
                    metadata={"skill": "release"})
        oversized = json.dumps(
            {"content": "x" * 200_000, "kind": "semantic", "metadata": {}}) + "\n"
        bundle = _write_crafted_bundle(
            tmp_path, "bad-overwrite.zip", json.dumps({"name": "release"}),
            _VALID_LINE + oversized)
        with pytest.raises(StoreError) as exc:
            import_skill(st, bundle, overwrite=True)
        assert exc.value.code == E_CONSTRAINT
        rows = st.conn.execute(
            "SELECT content FROM memories WHERE deleted_ms IS NULL").fetchall()
        assert [r[0] for r in rows] == ["original release note"]
    finally:
        st.close()


@pytest.fixture
def _export_store(tmp_path):
    st = conftest.make_store(tmp_path)
    st.remember("exportable row", kind="semantic", metadata={"skill": "exp"})
    yield st
    st.close()


def test_export_path_is_directory_is_oserror(tmp_path, _export_store):
    """DEFECT PIN (current behavior): _write_bundle's os.replace onto a
    directory raises raw OSError at the function layer. The CLI boundary
    converts it (cli.main handles OSError since 1d19f00); the function
    contract recorded here is the raw raise."""
    with pytest.raises(OSError):
        export_skill(_export_store, "exp", tmp_path)


def test_export_unwritable_parent_is_oserror(tmp_path, _export_store):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    with pytest.raises(OSError):
        export_skill(_export_store, "exp", blocker / "b.zip")
    assert [p for p in tmp_path.rglob("*.tmp")] == []


def test_export_replaces_symlink_itself_not_target(tmp_path, _export_store):
    """Atomic rename semantics: exporting onto a symlink path replaces the
    link, never writes through it to the target file."""
    import os

    target = tmp_path / "real.zip"
    target.write_bytes(b"ORIGINAL")
    link = tmp_path / "link.zip"
    try:
        os.symlink(target, link)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    export_skill(_export_store, "exp", link)
    assert target.read_bytes() == b"ORIGINAL"
    assert not link.is_symlink()
    with zipfile.ZipFile(link) as zf:
        assert "manifest.json" in zf.namelist()


def test_export_through_symlinked_directory_lands_in_target(
        tmp_path, _export_store):
    """A symlinked parent directory is followed (the operator named that
    path); the bundle lands in the real directory inside it."""
    import os

    real = tmp_path / "real"
    real.mkdir()
    linkdir = tmp_path / "linkdir"
    try:
        os.symlink(real, linkdir, target_is_directory=True)
    except OSError:
        pytest.skip("symlinks unavailable on this platform")
    result = export_skill(_export_store, "exp", linkdir / "s.zip")
    assert result["memories"] == 1
    assert (real / "s.zip").exists()


def test_query_stats_empty_table(tmp_path):
    st = conftest.make_store(tmp_path, query_log=True)
    try:
        stats = st.query_stats(hours=24.0)
        # `tenant` is None in the payload for the unscoped operator view: the
        # caller did not scope it, and reporting "default" would misreport a
        # whole-home aggregate as one tenant's.
        assert stats == {"window_hours": 24.0, "tenant": None, "total": 0,
                         "by_kind": {}, "top_queries": []}
        assert st.query_stats(hours=0.0)["top_queries"] == []
    finally:
        st.close()


def test_query_stats_aggregates_by_kind_and_top_queries(tmp_path):
    # freeze the store clock in the past so rows logged with the real wall
    # clock stay at or above the stats cutoff even for a zero-hour window
    # (avoids racing a coarse clock tick between logging and query_stats)
    st = conftest.make_store(tmp_path, query_log=True, now=lambda: time.time() - 60.0)
    try:
        st.remember("python decorators guide with examples")
        st.recall("python decorators", k=3)
        st.recall("python decorators", k=5)
        st.search("SELECT COUNT(*) AS n FROM memories", unscoped=True)
        stats = st.query_stats(hours=24.0)
        assert stats["window_hours"] == 24.0
        assert set(stats["by_kind"]) == {"recall", "search"}
        recall = stats["by_kind"]["recall"]
        assert recall["count"] == 2
        assert recall["max_ms"] >= recall["avg_ms"] >= 0
        assert stats["by_kind"]["search"]["count"] == 1
        queries = [entry["query"] for entry in stats["top_queries"]]
        assert queries[0] == "python decorators"
        assert all(entry["count"] >= 1 for entry in stats["top_queries"])
        # a zero-hour window still surfaces rows logged at now_ms
        narrow = st.query_stats(hours=0.0)
        assert set(narrow["by_kind"]) == {"recall", "search"}
    finally:
        st.close()
