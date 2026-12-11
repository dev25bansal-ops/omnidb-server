"""CLI operations: check, purge, export, import driven through cli.main().

Also pins the `serve-http` startup preflight (home lock -> stack build ->
credential refusal) at the CLI level: the refusals are the security contract,
and these tests are the only ones that exercise them through cli.main().

And the `re-embed --embedder fastembed` load-failure surface: a model that
cannot load (offline, bad HF_HOME, missing extra) must exit 2 with the
remedy named, never a traceback.

Finally, the handled-exception boundary: malformed TOML config, a corrupt
or unreadable database file, and unwritable output paths are operator-input
faults, so every command must surface them as exit 2 with a one-line error.
"""

import json

import pytest
from conftest import make_store

from omnidb_server import cli
from omnidb_server.server import _acquire_home_lock, _release_home_lock


def test_cli_check_reports_integrity_json(tmp_path, capsys):
    store = make_store(tmp_path)
    a = store.remember("cli check probe alpha")["id"]
    b = store.remember("cli check probe beta")["id"]
    store.link(a, b, label="related")
    store.close()

    assert cli.main(["check", "--home", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report) >= {"fts_integrity", "index_drift", "orphan_edges",
                           "wal_bytes", "soft_deleted"}
    assert report["fts_integrity"] == "ok"
    assert report["index_drift"] == 0
    assert report["orphan_edges"] == 0


def test_cli_purge_with_and_without_vacuum(tmp_path, capsys):
    store = make_store(tmp_path)
    gone = store.remember("purge me softly")["id"]
    store.remember("survivor row")
    store.forget(gone)
    store.close()

    assert cli.main(["purge", "--home", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"purged": 1}
    reopened = make_store(tmp_path)
    assert reopened.stats()["live"] == 1
    assert reopened.stats()["soft_deleted"] == 0
    reopened.close()

    store = make_store(tmp_path)
    store.forget(_last_live_id(store))
    store.close()
    assert cli.main(["purge", "--vacuum", "--home", str(tmp_path)]) == 0
    assert json.loads(capsys.readouterr().out) == {"purged": 1}


def _last_live_id(store):
    return int(store.conn.execute(
        "SELECT MAX(id) FROM memories WHERE deleted_ms IS NULL"
    ).fetchone()[0])


def test_cli_export_import_roundtrip_across_homes(tmp_path, capsys):
    src_home = tmp_path / "src"
    dst_home = tmp_path / "dst"
    dump = tmp_path / "ops.jsonl"

    store = make_store(src_home)
    a = store.remember("kubernetes ingress runbook")["id"]
    b = store.remember("kubectl rollout undo steps", kind="procedural",
                       trigger_patterns=["kubectl"])["id"]
    store.link(a, b, label="related")
    store.close()

    assert cli.main(["export", str(dump), "--home", str(src_home)]) == 0
    exported = json.loads(capsys.readouterr().out)
    assert exported["memories"] == 2
    assert exported["edges"] == 1
    assert exported["path"] == str(dump)
    assert exported["filters"]["kind"] is None  # default filter echoed
    full_lines = dump.read_text(encoding="utf-8").splitlines()
    full_kinds = [json.loads(line)["type"] for line in full_lines]
    assert full_kinds.count("memory") == 2 and full_kinds.count("edge") == 1

    # J-07: --kind slices the export
    import json as _json
    assert cli.main(["export", str(dump), "--home", str(src_home),
                     "--kind", "procedural"]) == 0
    filtered = dump.read_text(encoding="utf-8").splitlines()
    assert all(_json.loads(line)["kind"] == "procedural" for line in filtered), filtered
    assert len(filtered) == 1, filtered

    # J-05: atomic export leaves no .tmp siblings behind
    leftover = [p.name for p in tmp_path.glob("*.tmp")]
    assert not leftover, leftover

    dst_home.mkdir(parents=True)
    # J-07: re-export the unfiltered set for the import (capsys accumulates
    # across cli.main calls, so consume the prior output first)
    capsys.readouterr()
    assert cli.main(["export", str(dump), "--home", str(src_home)]) == 0
    import_capsys = capsys.readouterr()
    assert cli.main(["import", str(dump), "--home", str(dst_home)]) == 0
    imported = json.loads(import_capsys.out)
    assert imported["memories"] == 2 and imported["edges"] == 1

    reopened = make_store(dst_home)
    assert {h["id"] for h in reopened.recall("kubectl rollout", k=5)} >= {b}
    rows = reopened.search(f"SELECT src, dst FROM edges WHERE src = {a} AND dst = {b}", unscoped=True)
    assert rows["rows"] == [[a, b]]
    reopened.close()


def test_cli_import_refuses_non_empty_home_and_bad_file(tmp_path, capsys):
    src_home = tmp_path / "src"
    dump = tmp_path / "data.jsonl"
    store = make_store(src_home)
    store.remember("seed row for export")
    store.close()
    assert cli.main(["export", str(dump), "--home", str(src_home)]) == 0
    capsys.readouterr()

    dst_home = tmp_path / "dst"
    dst_home.mkdir()
    assert cli.main(["import", str(dump), "--home", str(dst_home)]) == 0
    with pytest.raises(SystemExit) as usage:
        cli.main(["import", "--home", str(dst_home)])
    assert usage.value.code == 2

    rc = cli.main(["import", str(dump), "--home", str(dst_home)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err and "[OMN-005]" in err


# --- serve-http preflight -------------------------------------------------
# `_cmd_serve_http` (cli.py) owns the home, builds the stack, then resolves
# tenant credentials BEFORE `run_http` binds a listener. Two refusals and one
# failure path are pinned here. No socket is bound in any of them: `run_http`
# is spied on (where it is imported, i.e. omnidb_server.http_server) and the
# refusal paths must never reach it.


@pytest.fixture
def _hermetic_http_env(monkeypatch):
    # Offline, deterministic stack: no model download, brute-force index.
    monkeypatch.setenv("OMNIDB_EMBEDDER", "hashing")
    monkeypatch.setenv("OMNIDB_VECTOR_INDEX", "brute")


def _reacquire_lock(home):
    """(fd, None) if the home lock can be taken now, else (None, OSError)."""
    result = _acquire_home_lock(home)
    if isinstance(result, OSError):
        return None, result
    return result, None


def test_serve_http_refused_when_home_lock_held(tmp_path, capsys):
    home = tmp_path / "home"
    home.mkdir()
    held_fd = _acquire_home_lock(home)
    assert isinstance(held_fd, int), "fixture: the test itself must hold the lock"
    try:
        rc = cli.main(["serve-http", "--home", str(home)])
    finally:
        _release_home_lock(held_fd)

    assert rc == 3
    err = capsys.readouterr().err
    assert "another process is using" in err
    assert str(home) in err
    # The refusal happens before build_stack: no database is created.
    assert not (home / "omnidb.db").exists()


def test_serve_http_build_stack_failure_releases_home_lock(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()

    def _boom(cfg):
        raise RuntimeError("stack boom")

    monkeypatch.setattr("omnidb_server.server.build_stack", _boom)
    with pytest.raises(RuntimeError, match="stack boom"):
        cli.main(["serve-http", "--home", str(home)])

    assert not (home / "omnidb.db").exists()
    fd, err = _reacquire_lock(home)
    assert err is None, f"home lock leaked after build_stack failure: {err}"
    _release_home_lock(fd)


def test_serve_http_without_tenant_credentials_refuses_before_listener(
        tmp_path, monkeypatch, capsys, _hermetic_http_env):
    home = tmp_path / "home"
    home.mkdir()

    listener_calls = []
    monkeypatch.setattr(
        "omnidb_server.http_server.run_http",
        lambda *args, **kwargs: listener_calls.append((args, kwargs)),
    )
    # TenantError is in cli.main's handled tuple: exit 2 with the guidance
    # message on stderr, no traceback. (Before the fix this escaped uncaught.)
    rc = cli.main(["serve-http", "--home", str(home)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err
    assert "requires at least one tenant credential" in err
    assert "Traceback" not in err
    # Fail-closed: the listener was never started.
    assert listener_calls == []
    # ...and the `finally` released the home lock on the way out.
    fd, lock_err = _reacquire_lock(home)
    assert lock_err is None, f"home lock leaked after credential refusal: {lock_err}"
    _release_home_lock(fd)


# --- re-embed fastembed load failure ---------------------------------------
# cli.py re-embed branch: FastEmbedEmbedder(...) is constructed inside a
# try/except that re-raises as EmbeddingError (naming the remedy: check
# network / HF_HOME), and EmbeddingError is in cli.main's handled tuple, so
# the surface is exit 2 with a one-line error — no traceback. The load
# happens before reembed_home touches the home, so a failed load must also
# leave no database behind.


def test_reembed_fastembed_load_failure_exits_2_without_traceback(
        tmp_path, monkeypatch, capsys):
    from omnidb_server import embeddings

    home = tmp_path / "home"
    home.mkdir()

    def _boom(self, *args, **kwargs):
        raise RuntimeError("synthetic load failure")

    monkeypatch.setattr(embeddings.FastEmbedEmbedder, "__init__", _boom)

    rc = cli.main(["re-embed", "--embedder", "fastembed", "--yes",
                   "--home", str(home)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err
    assert "cannot load fastembed model" in err
    assert "check network / HF_HOME" in err
    assert "synthetic load failure" in err
    assert "Traceback" not in err
    # The target embedder is built before reembed_home opens the home, so a
    # failed load performs no writable initialization.
    assert not (home / "omnidb.db").exists()


# --- handled-exception boundary ---------------------------------------------
# cli.main catches (StoreError, DbError, EmbeddingError, VectorIndexError,
# ConfigError, TenantError) -> exit 2. Everything below that used to escape
# as a traceback is an operator-input fault (malformed config file, corrupt
# database file, unwritable output path) and must join that tuple's class:
# exit 2, "omnidb-server: error: ...", no Traceback. `doctor` is the
# exception by design: it catches config errors itself and reports them in
# its JSON payload with exit 4 (pinned in test_doctor_truthfulness.py).


@pytest.fixture
def _seeded_home(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    store = make_store(home)
    store.remember("boundary probe row")
    store.close()
    return home


@pytest.mark.parametrize("argv", [
    ["config"],
    ["stats"],
    ["check"],
    ["purge"],
    ["remember", "x"],
    ["recall", "q"],
    ["compact"],
    ["consolidate"],
    ["export", "out.jsonl"],
    ["import", "in.jsonl"],
    ["skill", "list"],
    ["query-log"],
    ["query-stats"],
    ["tenants"],
    ["schema"],
    ["briefing"],
    ["backup", "snap"],
    ["re-embed", "--embedder", "hashing", "--yes"],
])
def test_malformed_toml_exits_2_without_traceback(tmp_path, capsys, argv):
    home = tmp_path / "home"
    home.mkdir()
    (home / "omnidb.toml").write_text("not = [valid toml", encoding="utf-8")

    rc = cli.main(argv + ["--home", str(home)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err
    assert "omnidb.toml" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("argv", [
    ["stats"], ["check"], ["purge"], ["remember", "x"], ["recall", "q"],
    ["export", "out.jsonl"],
])
def test_corrupt_or_unreadable_db_exits_2_without_traceback(tmp_path, capsys, argv):
    home = tmp_path / "home"
    home.mkdir()
    (home / "omnidb.db").write_bytes(b"garbage not sqlite")

    rc = cli.main(argv + ["--home", str(home)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err
    assert "file is not a database" in err
    assert "Traceback" not in err


@pytest.mark.parametrize("argv", [
    ["stats"], ["check"], ["purge"], ["remember", "x"], ["recall", "q"],
])
def test_db_path_is_a_directory_exits_2_without_traceback(tmp_path, capsys, argv):
    home = tmp_path / "home"
    home.mkdir()
    (home / "omnidb.db").mkdir()

    rc = cli.main(argv + ["--home", str(home)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err
    # sqlite's wording for this fault is platform-specific ("unable to open
    # database file" on Windows, "disk I/O error" on Linux); the contract is
    # exit 2 with a one-line error, not the library's phrasing.
    assert "error:" in err and err.count("\n") <= 1
    assert "Traceback" not in err


def test_export_to_unwritable_path_exits_2_without_traceback(
        tmp_path, capsys, _seeded_home):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")

    rc = cli.main(["export", str(blocker / "out.jsonl"),
                   "--home", str(_seeded_home)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err
    assert "Traceback" not in err


def test_backup_to_unwritable_dest_exits_2_without_traceback(
        tmp_path, capsys, _seeded_home):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")

    rc = cli.main(["backup", str(blocker / "snap"),
                   "--home", str(_seeded_home)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err
    assert "Traceback" not in err


def test_skill_export_to_unwritable_path_exits_2_without_traceback(
        tmp_path, capsys, _seeded_home):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")

    rc = cli.main(["skill", "export", "nope", str(blocker / "b.zip"),
                   "--home", str(_seeded_home)])

    assert rc == 2
    err = capsys.readouterr().err
    assert "omnidb-server: error:" in err
    assert "Traceback" not in err
