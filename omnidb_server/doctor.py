"""Environment health report behind `omnidb-server doctor` (informational, never exits non-zero)."""

from __future__ import annotations

import os
import platform
import shutil
import sqlite3
import sys
from importlib.util import find_spec
from pathlib import Path

from .config import Config
from .embeddings import HashingEmbedder

_MIN_FREE_BYTES = 64 * 1024 * 1024


def _resolve_home(home: str | None) -> Path:
    if home:
        return Path(home)
    env = os.environ.get("OMNIDB_HOME")
    return Path(env) if env else Path.home() / ".omnidb"


def _optional_dep(module: str, role: str) -> dict:
    if find_spec(module) is not None:
        return {"ok": True, "detail": f"installed ({role})"}
    return {"ok": True, "detail": f"not installed (optional; {role})"}


def _fts5_check() -> dict:
    try:
        probe = sqlite3.connect(":memory:")
        try:
            probe.execute("CREATE VIRTUAL TABLE fts5_probe USING fts5(c)")
        finally:
            probe.close()
    except sqlite3.Error as exc:
        return {"ok": False, "detail": f"unavailable: {exc}"}
    return {"ok": True, "detail": "available"}


def _db_presence(target: Path) -> tuple[str, str]:
    """Classify <target>/omnidb.db as absent, present-regular-file, or
    present-but-not-a-file. Returns (state, detail-for-the-not-a-file case).

    `is_file()` is False for a directory, so peeks keyed on it reported a
    directory-in-place-of-the-database as "no database yet" with ok=True —
    a corrupt home reading as a fresh one. Absence is informational;
    presence of the wrong kind is a failure the operator must see.
    """
    db_path = target / "omnidb.db"
    if not db_path.exists():
        return "absent", ""
    if not db_path.is_file():
        return "not_a_file", f"{db_path} exists but is not a regular file"
    return "present", ""


def _index_check(target: Path) -> dict:
    state, detail = _db_presence(target)
    if state == "absent":
        return {"ok": True, "detail": "no database yet (run `omnidb-server init`)"}
    if state == "not_a_file":
        return {"ok": False, "detail": detail}
    db_path = target / "omnidb.db"
    try:
        # mode=ro never creates or migrates the file; a pure peek at meta
        ro = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            row = ro.execute("SELECT value FROM meta WHERE key = 'vec_kind'").fetchone()
        finally:
            ro.close()
    except sqlite3.Error as exc:
        return {"ok": False, "detail": f"cannot read {db_path.name}: {exc}"}
    kind = row[0] if row else None
    return {"ok": True, "detail": f"kind={kind or 'unset'} (from meta)"}


def _recovery_check(target: Path) -> dict:
    """AUDIT follow-up: surface pending recovery work (the markers behind
    AUDIT-I01/I03/I16) so operators can see what the next open will heal.
    Read-only peek. Pending work is informational, never a failure; a marker
    that cannot be read or is the wrong shape IS a failure, because silently
    reporting a wrong count is worse than reporting none."""
    db_path = target / "omnidb.db"
    state, detail = _db_presence(target)
    if state == "absent":
        return {"ok": True, "detail": "no database yet"}
    if state == "not_a_file":
        return {"ok": False, "detail": detail}
    try:
        ro = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            rows = dict(ro.execute("SELECT key, value FROM meta"))
        finally:
            ro.close()
    except sqlite3.Error as exc:
        return {"ok": False, "detail": f"cannot read meta: {exc}"}
    pending: list[str] = []
    if rows.get("index_dirty") == "1":
        pending.append("index_dirty (sidecar lagging rows)")
    pending_reembed = rows.get("pending_reembed", "[]")
    try:
        import json as _json

        # Decode INSIDE the guard: json.JSONDecodeError subclasses ValueError,
        # but the decode used to sit outside the try, so an unparseable
        # marker escaped as a traceback instead of failing this check closed.
        decoded = _json.loads(pending_reembed)
        # Check the SHAPE of the parsed value, not the length of it. The
        # original code did `len(_json.loads(...))`, so `len()` always returned
        # a non-negative int and the guard below it was unreachable: a JSON
        # *object* marker was counted as one content revision and reported
        # ok:True. The shape must be tested on the decoded value, before len().
        if not isinstance(decoded, list):
            return {
                "ok": False,
                "detail": "pending_reembed marker is not a JSON list; repair or "
                          "clear it before relying on recovery",
            }
        if not all(isinstance(item, (int, str)) for item in decoded):
            return {
                "ok": False,
                "detail": "pending_reembed marker holds non-id entries; repair "
                          "or clear it before relying on recovery",
            }
        n_pending = len(decoded)
    except (TypeError, ValueError):
        return {
            "ok": False,
            "detail": "pending_reembed marker is unreadable; repair or clear it "
                      "before relying on recovery",
        }
    if n_pending > 0:
        pending.append(f"pending_reembed ({n_pending} content revisions)")
    if rows.get("reembed_pending") is not None:
        pending.append("reembed_pending (interrupted embedder migration)")
    if rows.get("compaction_due") == "1":
        pending.append("compaction_due (scheduled index rebuild)")
    if not pending:
        return {"ok": True, "detail": "clean (no pending recovery work)"}
    return {"ok": True, "detail": "; ".join(pending) + " — next open reconciles from rows"}


def _home_check(target: Path) -> dict:
    if not target.exists():
        return {"ok": True, "detail": "missing (create with `omnidb-server init`)"}
    if not target.is_dir():
        return {"ok": False, "detail": f"not a directory: {target}"}
    if not os.access(target, os.W_OK):
        return {"ok": False, "detail": f"not writable: {target}"}
    return {"ok": True, "detail": f"exists and writable: {target}"}


def _disk_check(target: Path) -> dict:
    probe_dir = target if target.exists() else next(
        (p for p in target.parents if p.exists()), Path.cwd()
    )
    try:
        free = shutil.disk_usage(probe_dir).free
    except OSError as exc:
        return {"ok": False, "detail": f"cannot measure: {exc}"}
    return {"ok": free >= _MIN_FREE_BYTES, "detail": f"{free} bytes free on {probe_dir}"}


def _lock_check(target: Path) -> dict:
    """Probe the single-writer lock by trying to take it (ARCH-05): the .lock
    file persists after a clean or dirty exit by design — only holding the
    OS lock means a server is running."""
    if not (target / "omnidb.db").is_file():
        # A directory in place of the database is reported by the index and
        # recovery checks; the lock question is moot until then. Absence is
        # the informational case this branch exists for.
        return {"ok": True, "detail": "absent (no database yet)"}
    lock = target / ".lock"
    try:
        fd = os.open(str(lock), os.O_RDWR | os.O_CREAT, 0o600)
    except OSError as exc:
        return {"ok": False, "detail": f"cannot open {lock}: {exc}"}
    try:
        os.write(fd, b"0")
        os.lseek(fd, 0, os.SEEK_SET)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        return {"ok": True, "detail": "free (no server holds the home lock)"}
    except OSError:
        return {"ok": False, "detail": f"{lock} is held by a running server"}
    finally:
        os.close(fd)


def run_doctor(home: str | None) -> dict:
    """Gather environment checks as {"ok": bool, "checks": {name: {"ok", "detail"}}}.

    Pure: no prints, no writes, no model downloads. The embedder probe builds a
    HashingEmbedder directly (offline-safe) and only reports the configured
    setting; resolving cfg.embedder=fastembed for real would trigger a download.
    """
    checks: dict[str, dict] = {
        "python": {"ok": True, "detail": platform.python_version()},
        "platform": {"ok": True, "detail": platform.platform()},
        "sqlite": {"ok": True, "detail": f"sqlite3 {sqlite3.sqlite_version}"},
        "fts5": _fts5_check(),
        "hnswlib": _optional_dep("hnswlib", "vector index backend; brute-force fallback exists"),
        "fastembed": _optional_dep("fastembed", "semantic embedder; hashing fallback exists"),
    }

    target = _resolve_home(home)
    try:
        cfg = Config.load(home)
        target = Path(cfg.home)
    except Exception as exc:  # a broken config must not crash an informational report
        checks["embedder"] = {"ok": False, "detail": f"config error: {exc}"}
    else:
        probe = HashingEmbedder()
        checks["embedder"] = {
            "ok": True,
            "detail": (f"cfg.embedder={cfg.embedder!r}; offline resolution {probe.name} "
                       f"(dim {probe.dim}); fastembed model download not attempted"),
        }

    checks["index"] = _index_check(target)
    checks["recovery"] = _recovery_check(target)
    checks["home"] = _home_check(target)
    checks["disk"] = _disk_check(target)
    checks["lock"] = _lock_check(target)
    return {"ok": all(check["ok"] for check in checks.values()), "checks": checks}
