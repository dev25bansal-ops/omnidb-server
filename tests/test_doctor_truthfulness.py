from __future__ import annotations

# Boundary-truthfulness pins for `doctor`'s JSON report and exit mapping.
# Branch-level recovery semantics (marker shapes, healed flags, per-marker
# reporting) live in the tests above the boundary section at the end of this
# file; that section pins only the output contract: structured JSON always,
# every check present, exit 0/4 consistent with the report's ok flag.
import json
import sqlite3
from pathlib import Path

from conftest import make_store

from omnidb_server import cli, doctor, portability
from omnidb_server import db as dbmod
from omnidb_server.embeddings import Embedder
from omnidb_server.server import _acquire_home_lock, _release_home_lock


class _AlternateEmbedder(Embedder):
    name = "alternate-v1"
    dim = 8

    def encode(self, texts: list[str]):
        import numpy as np

        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            vectors[row, 0] = float(len(text))
        return vectors


class _ExistingHnswIndex:
    kind = "hnsw"

    def __init__(self, path: Path, dim: int):
        self.path = path
        self.dim = dim

    def indexed_ids(self):
        return {1}

    def active_count(self):
        return 1

    def persist(self):
        return None


def _set_meta(home: Path, key: str, value: str) -> None:
    conn = sqlite3.connect(home / "omnidb.db")
    try:
        conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        conn.commit()
    finally:
        conn.close()


def _make_hnsw_store(home: Path):
    store = make_store(home)
    store.remember("sidecar preservation probe")
    store.close()
    hnsw_path = home / "tenant-default.hnsw"
    hnsw_path.write_bytes(b"existing-index")
    deleted_path = home / "tenant-default.hnsw.deleted.json"
    deleted_path.write_text("[]", encoding="utf-8")
    store = make_store(home)
    _set_meta(home, "vec_kind", "hnsw")
    # Replace just the default tenant's backend, the way a corrupted
    # sidecar actually presents itself. Assigning to `store.index` would
    # bypass the constructor's wrap (ADR-08 / W3-3).
    store.index.replace_backend(
        "default", _ExistingHnswIndex(hnsw_path, store.embedder.dim))
    return store, hnsw_path, deleted_path


def test_doctor_cli_uses_health_status_as_exit_code(tmp_path, capsys, monkeypatch):
    assert cli.main(["doctor", "--home", str(tmp_path)]) == 0
    capsys.readouterr()

    reports = iter(({"ok": False, "checks": {}}, {"ok": True, "checks": {}}))
    monkeypatch.setattr(doctor, "run_doctor", lambda home: next(reports))
    assert cli.main(["doctor", "--home", str(tmp_path)]) == 4
    assert json.loads(capsys.readouterr().out)["ok"] is False
    assert cli.main(["doctor", "--home", str(tmp_path)]) == 0


def test_doctor_reports_corrupt_pending_reembed_as_failure(tmp_path):
    store = make_store(tmp_path)
    store.remember("doctor pending marker probe")
    store.close()
    _set_meta(tmp_path, "pending_reembed", "not-json")

    report = doctor.run_doctor(str(tmp_path))
    recovery = report["checks"]["recovery"]

    assert report["ok"] is False
    assert recovery["ok"] is False
    assert "pending_reembed" in recovery["detail"]
    assert "unreadable" in recovery["detail"]


def test_doctor_rejects_a_json_object_pending_reembed(tmp_path):
    """BUG-A1-09: a valid-JSON, wrong-SHAPE marker must not read as clean.

    The original code did ``len(_json.loads(...))``. ``len()`` always returns a
    non-negative int, so the shape guard beneath it was unreachable: an object
    marker like ``{"5": "x"}`` counted as ONE content revision and was
    reported ``ok:True``. This is the case the audit named — not the corrupt
    one, which was already handled and tested.
    """
    store = make_store(tmp_path)
    store.remember("doctor shape probe")
    store.close()
    _set_meta(tmp_path, "pending_reembed", '{"5": "x"}')

    report = doctor.run_doctor(str(tmp_path))
    recovery = report["checks"]["recovery"]

    assert report["ok"] is False
    assert recovery["ok"] is False
    assert "pending_reembed" in recovery["detail"]
    assert "not a JSON list" in recovery["detail"]


def test_doctor_rejects_a_list_of_non_id_entries(tmp_path):
    """A list of the wrong element type is also a shape failure."""
    store = make_store(tmp_path)
    store.remember("doctor element probe")
    store.close()
    _set_meta(tmp_path, "pending_reembed", '[{"id": 1}]')

    report = doctor.run_doctor(str(tmp_path))
    recovery = report["checks"]["recovery"]

    assert recovery["ok"] is False
    assert "non-id entries" in recovery["detail"]


def test_doctor_accepts_a_well_formed_pending_reembed_list(tmp_path):
    """Control: the shape check must not reject the real marker format."""
    store = make_store(tmp_path)
    store.remember("doctor real marker probe")
    store.close()
    _set_meta(tmp_path, "pending_reembed", "[1, 2]")

    report = doctor.run_doctor(str(tmp_path))
    recovery = report["checks"]["recovery"]

    assert recovery["ok"] is True
    assert "2 content revisions" in recovery["detail"]


def test_doctor_reports_absent_pending_reembed_as_clean(tmp_path):
    store = make_store(tmp_path)
    store.remember("doctor clean marker probe")
    store.close()
    _set_meta(tmp_path, "pending_reembed", "[]")

    report = doctor.run_doctor(str(tmp_path))
    recovery = report["checks"]["recovery"]

    assert report["ok"] is True
    assert recovery["ok"] is True
    assert "clean" in recovery["detail"]


def test_doctor_cli_reports_lock_failure_with_nonzero_status(tmp_path, capsys):
    store = make_store(tmp_path)
    store.close()
    fd = _acquire_home_lock(tmp_path)
    try:
        assert not isinstance(fd, OSError)
        assert cli.main(["doctor", "--home", str(tmp_path)]) == 4
    finally:
        _release_home_lock(fd)
    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert "held by a running server" in report["checks"]["lock"]["detail"]


def test_reembed_constructor_failure_preserves_existing_sidecar(tmp_path, monkeypatch):
    store, hnsw_path, deleted_path = _make_hnsw_store(tmp_path)
    original_deleted = deleted_path.read_bytes()
    try:
        from omnidb_server import vector_index

        def failing_constructor(*args, **kwargs):
            raise vector_index.VectorIndexError("constructor failed")

        # Patch the HnswlibIndex *name* reembed_home resolves. Patching the
        # class object would break every isinstance() in the package — the
        # router's own `kind` runs during the rebuild.
        monkeypatch.setattr(portability, "HnswlibIndex", failing_constructor,
                            raising=False)
        # The constructor failure degrades to the brute backend rather than
        # aborting: the old sidecar is already staged aside at that point, and
        # leaving the home with no index would be strictly worse than a slower
        # backend. What matters here is that the *existing* sidecar survives.
        assert portability.reembed_home(tmp_path, _AlternateEmbedder(),
                                        assume_yes=True) is not None
    finally:
        store.conn.close()

    # The preserved sidecar is the hnsw one: the constructor failed, the
    # re-embed degraded to brute for the *new* generation, and the original
    # bytes were restored rather than clobbered.
    assert deleted_path.read_bytes() == original_deleted
    assert hnsw_path.exists(), "the existing hnsw sidecar was removed"
    reopened = make_store(tmp_path, embedder="alternate-v1",
                         embedder_impl=_AlternateEmbedder())
    try:
        assert reopened.stats()["live"] == 1
    finally:
        reopened.close()


def test_snapshot_rotation_reports_prune_failure_without_failing_backup(tmp_path, monkeypatch, capsys):
    store = make_store(tmp_path / "home")
    store.remember("snapshot rotation probe")
    backups = tmp_path / "backups"
    old_snapshot = backups / "snapshot-20000101T000000000000"
    old_snapshot.mkdir(parents=True)
    (old_snapshot / "omnidb.db").write_bytes(b"old")

    def fail_remove(path, ignore_errors=False):
        raise OSError("snapshot is in use")

    monkeypatch.setattr(portability.shutil, "rmtree", fail_remove)
    report = portability.backup_home(store, backups, keep=1)

    assert Path(report["dest"]).is_dir()
    assert old_snapshot.is_dir()
    assert report["pruned"] == []
    assert report["prune_errors"]
    assert report["prune_errors"][0].startswith("snapshot-20000101T000000000000:")
    assert "in use" in report["prune_errors"][0]
    assert "in use" in capsys.readouterr().err
    store.close()


def test_doctor_reports_unreadable_database_without_raising(tmp_path):
    """A garbage omnidb.db is exactly when the operator runs doctor: both
    sqlite-peek checks must fail closed with a readable detail, the report
    must still be returned (never raise), and overall ok must be False."""
    db_path = tmp_path / "omnidb.db"
    db_path.write_bytes(b"not a sqlite database at all" * 8)

    report = doctor.run_doctor(str(tmp_path))

    assert report["ok"] is False
    index = report["checks"]["index"]
    recovery = report["checks"]["recovery"]
    assert index["ok"] is False
    assert "cannot read omnidb.db" in index["detail"]
    assert recovery["ok"] is False
    assert "cannot read meta" in recovery["detail"]
    # The healthy checks still ran: a corrupt database does not take the
    # rest of the report down with it.
    assert report["checks"]["home"]["ok"] is True
    assert report["checks"]["lock"]["ok"] is True


def test_doctor_cli_returns_4_for_unreadable_database(tmp_path, capsys):
    (tmp_path / "omnidb.db").write_bytes(b"\x00garbage" * 64)

    assert cli.main(["doctor", "--home", str(tmp_path)]) == 4

    report = json.loads(capsys.readouterr().out)
    assert report["ok"] is False
    assert "cannot read omnidb.db" in report["checks"]["index"]["detail"]
    assert "cannot read meta" in report["checks"]["recovery"]["detail"]


def test_doctor_reports_config_error_and_still_checks_the_rest(tmp_path, capsys):
    """An invalid omnidb.toml fails only the embedder check: the database
    checks (against the CLI home, since cfg never resolved) still run, and
    the CLI maps the report to exit code 4."""
    (tmp_path / "omnidb.toml").write_text("bogus_key = 1\n", encoding="utf-8")

    report = doctor.run_doctor(str(tmp_path))

    assert report["ok"] is False
    embedder = report["checks"]["embedder"]
    assert embedder["ok"] is False
    assert "config error" in embedder["detail"]
    for name in ("index", "recovery", "home", "disk", "lock"):
        assert name in report["checks"]

    assert cli.main(["doctor", "--home", str(tmp_path)]) == 4
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_doctor_reports_synmalformed_toml_as_config_error(tmp_path):
    (tmp_path / "omnidb.toml").write_text("embedder = [\n", encoding="utf-8")

    report = doctor.run_doctor(str(tmp_path))

    assert report["ok"] is False
    assert report["checks"]["embedder"]["ok"] is False
    assert "config error" in report["checks"]["embedder"]["detail"]


def test_doctor_pending_recovery_markers_stay_informational(tmp_path):
    """Every recovery marker set at once: recovery stays ok (the next open
    heals it) and the detail names each marker. ``reembed_pending`` carries
    the real JSON payload shape, not a bare flag."""
    conn = dbmod.connect(tmp_path)
    conn.close()
    store = make_store(tmp_path)
    store.close()
    _set_meta(tmp_path, "index_dirty", "1")
    _set_meta(tmp_path, "pending_reembed", "[7, 8]")
    _set_meta(tmp_path, "reembed_pending", '{"embedder": "other", "dim": 8}')
    _set_meta(tmp_path, "compaction_due", "1")

    report = doctor.run_doctor(str(tmp_path))
    recovery = report["checks"]["recovery"]

    assert report["ok"] is True
    assert recovery["ok"] is True
    for marker in ("index_dirty", "pending_reembed", "reembed_pending",
                   "compaction_due"):
        assert marker in recovery["detail"]


def test_doctor_index_kind_is_unset_before_vec_kind_and_named_after(tmp_path):
    conn = dbmod.connect(tmp_path)
    conn.close()

    report = doctor.run_doctor(str(tmp_path))
    assert report["checks"]["index"]["ok"] is True
    assert "kind=unset" in report["checks"]["index"]["detail"]

    _set_meta(tmp_path, "vec_kind", "hnsw")
    report = doctor.run_doctor(str(tmp_path))
    assert report["checks"]["index"]["ok"] is True
    assert "kind=hnsw" in report["checks"]["index"]["detail"]


def _fresh_home_with_meta(tmp_path: Path, markers: dict[str, str]) -> Path:
    conn = dbmod.connect(tmp_path)
    conn.close()
    for key, value in markers.items():
        _set_meta(tmp_path, key, value)
    return tmp_path


def test_doctor_healed_recovery_flags_read_clean(tmp_path):
    """Negative branch of the flag checks: ``"0"`` is the healed value the
    open path writes back (store.py clears index_dirty/compaction_due to
    ``"0"``, it does not delete the keys), and a present-but-healed marker
    must not be reported as pending work. This pins the ``== "1"`` guards
    against a truthiness regression."""
    _fresh_home_with_meta(tmp_path, {
        "index_dirty": "0",
        "compaction_due": "0",
        "pending_reembed": "[]",
    })

    report = doctor.run_doctor(str(tmp_path))
    recovery = report["checks"]["recovery"]

    assert report["ok"] is True
    assert recovery["ok"] is True
    assert "clean" in recovery["detail"]
    for marker in ("index_dirty", "compaction_due", "pending_reembed"):
        assert marker not in recovery["detail"]


def test_doctor_single_recovery_marker_names_only_itself(tmp_path):
    """Each pending marker on its own: the detail names that marker (with
    its gloss), does not leak the others, and carries the reconcile suffix.
    The joint test above cannot catch a copy-paste swap between the
    ``pending.append`` lines; isolation can."""
    cases = [
        ({"index_dirty": "1"}, "index_dirty (sidecar lagging rows)"),
        ({"reembed_pending": '{"embedder": "other", "dim": 8}'},
         "reembed_pending (interrupted embedder migration)"),
        ({"compaction_due": "1"}, "compaction_due (scheduled index rebuild)"),
    ]
    all_markers = ("index_dirty", "pending_reembed", "reembed_pending",
                   "compaction_due")
    for markers, expected in cases:
        home = _fresh_home_with_meta(tmp_path / expected.split()[0], markers)
        report = doctor.run_doctor(str(home))
        recovery = report["checks"]["recovery"]

        assert report["ok"] is True
        assert recovery["ok"] is True
        assert expected in recovery["detail"]
        assert "next open reconciles from rows" in recovery["detail"]
        present = expected.split()[0]
        for marker in all_markers:
            if marker != present:
                assert marker not in recovery["detail"]


def test_doctor_empty_reembed_pending_value_still_counts_as_pending(tmp_path):
    """``reembed_pending`` is a presence marker (``is not None``), unlike the
    ``== "1"`` flags: even an empty-string value means an interrupted
    migration is recorded. Pins the asymmetry so it is not "fixed" into a
    truthiness check that would silently drop a pending re-embed."""
    _fresh_home_with_meta(tmp_path, {"reembed_pending": ""})

    report = doctor.run_doctor(str(tmp_path))
    recovery = report["checks"]["recovery"]

    assert report["ok"] is True
    assert recovery["ok"] is True
    assert "reembed_pending (interrupted embedder migration)" in recovery["detail"]


def test_doctor_index_kind_reports_brute_from_meta(tmp_path):
    _fresh_home_with_meta(tmp_path, {"vec_kind": "brute"})

    report = doctor.run_doctor(str(tmp_path))

    assert report["checks"]["index"]["ok"] is True
    assert "kind=brute" in report["checks"]["index"]["detail"]


def test_doctor_index_kind_empty_value_reads_as_unset(tmp_path):
    """The ``kind or 'unset'`` fallback: a present-but-empty ``vec_kind``
    must read as unset, not render ``kind= (from meta)``."""
    _fresh_home_with_meta(tmp_path, {"vec_kind": ""})

    report = doctor.run_doctor(str(tmp_path))

    assert report["checks"]["index"]["ok"] is True
    assert "kind=unset" in report["checks"]["index"]["detail"]


# --- output boundary: JSON shape + exit mapping -----------------------------
# run_doctor must never raise, must always return every check, and the CLI
# must map ok -> 0 / not-ok -> 4 with the report as parseable JSON on stdout
# and nothing else (no traceback, no stderr noise). Faults covered here at
# the contract level only; branch semantics are pinned above.

_DOCTOR_CHECKS = {
    "python", "platform", "sqlite", "fts5", "hnswlib", "fastembed",
    "embedder", "index", "recovery", "home", "disk", "lock",
}


def _assert_doctor_contract(report, capsys=None):
    assert set(report["checks"]) == _DOCTOR_CHECKS
    for check in report["checks"].values():
        assert isinstance(check["ok"], bool)
        assert isinstance(check["detail"], str)
    assert report["ok"] is all(c["ok"] for c in report["checks"].values())
    json.dumps(report)  # must be serializable as-is
    if capsys is not None:
        captured = capsys.readouterr()
        assert json.loads(captured.out) == report
        assert "Traceback" not in captured.err


def test_doctor_db_is_directory_reports_failure_not_absent(tmp_path):
    """A directory where omnidb.db belongs is corruption, not a missing
    database: is_file() is False for a directory, so the peeks used to
    report "no database yet" and ok=True for a home that cannot open."""
    (tmp_path / "omnidb.db").mkdir()

    report = doctor.run_doctor(str(tmp_path))

    _assert_doctor_contract(report)
    assert report["ok"] is False
    assert report["checks"]["index"]["ok"] is False
    assert "not a regular file" in report["checks"]["index"]["detail"]
    assert report["checks"]["recovery"]["ok"] is False


def test_doctor_cli_db_is_directory_exit_4(tmp_path, capsys):
    (tmp_path / "omnidb.db").mkdir()

    assert cli.main(["doctor", "--home", str(tmp_path)]) == 4
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["ok"] is False
    assert "Traceback" not in captured.err


def test_doctor_unparseable_pending_reembed_marker_fails_closed(tmp_path):
    """The marker value "{not json" must fail the recovery check, not read
    as clean: json.JSONDecodeError is a ValueError, but the guard caught
    (TypeError, ValueError) from the shape check only — after the fix the
    decode itself is inside the guard."""
    _fresh_home_with_meta(tmp_path, {"pending_reembed": "{not json"})

    report = doctor.run_doctor(str(tmp_path))

    _assert_doctor_contract(report)
    assert report["ok"] is False
    assert report["checks"]["recovery"]["ok"] is False
    assert "unreadable" in report["checks"]["recovery"]["detail"]


def test_doctor_missing_home_shape_and_exit(tmp_path, capsys):
    home = tmp_path / "absent"
    assert cli.main(["doctor", "--home", str(home)]) == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    _assert_doctor_contract(report)
    assert report["ok"] is True
    assert "Traceback" not in captured.err


def test_doctor_corrupt_sidecar_only_stays_informational(tmp_path):
    """Sidecar-only corruption is not a doctor failure: no check reads the
    sidecars (rows are the source of truth; open reconciles), so the
    report stays ok and complete."""
    store = make_store(tmp_path)
    store.remember("sidecar probe row")
    store.close()
    (tmp_path / "vectors.npz").write_bytes(b"garbage sidecar")

    report = doctor.run_doctor(str(tmp_path))

    _assert_doctor_contract(report)
    assert report["ok"] is True


def test_doctor_missing_meta_table_fails_index_and_recovery(tmp_path):
    conn = sqlite3.connect(tmp_path / "omnidb.db")
    conn.execute("CREATE TABLE t(x)")
    conn.commit()
    conn.close()

    report = doctor.run_doctor(str(tmp_path))

    _assert_doctor_contract(report)
    assert report["ok"] is False
    assert report["checks"]["index"]["ok"] is False
    assert report["checks"]["recovery"]["ok"] is False


def test_doctor_home_path_is_a_file_reports_not_usable(tmp_path):
    """--home pointing at a regular file: the home check must fail (it is
    not a usable home directory) instead of reporting "exists and
    writable" via os.access on the file."""
    not_a_home = tmp_path / "afile"
    not_a_home.write_text("x", encoding="utf-8")

    report = doctor.run_doctor(str(not_a_home))

    _assert_doctor_contract(report)
    assert report["ok"] is False
    assert report["checks"]["home"]["ok"] is False
    assert "not a directory" in report["checks"]["home"]["detail"]
