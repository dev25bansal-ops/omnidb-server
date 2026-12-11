"""Cross-process concurrency pins for the home lock (tick 50).

The ownership contract under test (server.py AUDIT-I02/I20): exactly one
process holds ``<home>/.lock`` (flock on POSIX, msvcrt byte-range on
Windows); a second owned opener is refused *before* any writable
initialization with a typed ``StoreError(OMN-005)`` (CLI: exit 2 one-line,
``serve``: exit 3); the OS releases the lock on process death by any
means, clean or abrupt; read-only openers never take the lock and read a
WAL snapshot while a writer holds the home; stale ``.lock`` *contents*
are meaningless (advisory lock, not a pid file).

Determinism: every subprocess synchronizes on ready-files (written after
the lock/row state exists), never on sleeps-for-sync — sleeps appear
only as poll intervals inside bounded waits. Kills use ``proc.kill()``.
Every wait has a deadline so a hang fails fast instead of wedging CI.

Subprocess scripts are generated into ``tmp_path`` at runtime (not
fixtures shipped in the repo): the parent test stays readable, and the
child's ``sys.path`` is pinned to this checkout so imports resolve to
``D:\\OMNIDB\\omnidb-server`` regardless of the child's cwd/env.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from conftest import make_store

from omnidb_server.config import Config
from omnidb_server.server import open_owned_store

_REPO = Path(__file__).resolve().parent.parent
_TIMEOUT = 60  # per subprocess; generous for slow CI, fatal for a hang

_HOLDER = textwrap.dedent(
    """
    import pathlib, sys, time
    sys.path.insert(0, {repo!r})
    from omnidb_server.config import Config
    from omnidb_server.server import open_owned_store

    home = pathlib.Path(sys.argv[1])
    ready = pathlib.Path(sys.argv[2])
    mode = sys.argv[3]
    with open_owned_store(Config(home, embedder="hashing",
                                 vector_index="brute")) as st:
        st.remember("holder row alpha")
        ready.write_text("ready", encoding="utf-8")
        if mode == "hold":
            while True:
                time.sleep(0.05)
    """
)

_SECOND = textwrap.dedent(
    """
    import pathlib, sys
    sys.path.insert(0, {repo!r})
    from omnidb_server.config import Config
    from omnidb_server.server import open_owned_store, open_read_only_store

    home = pathlib.Path(sys.argv[1])
    cfg = Config(home, embedder="hashing", vector_index="brute")
    try:
        with open_owned_store(cfg) as st:
            print("OPENED", st._live_count())
    except Exception as exc:
        print("REFUSED", type(exc).__name__, getattr(exc, "code", "?"))
    """
)

_READER = textwrap.dedent(
    """
    import pathlib, sys
    sys.path.insert(0, {repo!r})
    from omnidb_server.config import Config
    from omnidb_server.server import open_read_only_store

    home = pathlib.Path(sys.argv[1])
    st = open_read_only_store(Config(home, embedder="hashing",
                                    vector_index="brute"))
    try:
        rows = st.recall("holder row alpha", k=5)
        print("READ", len(rows))
        for row in rows:
            print(row["content"])
    finally:
        st.close()
    """
)

_WRITER = textwrap.dedent(
    """
    import pathlib, sys, time
    sys.path.insert(0, {repo!r})
    from omnidb_server.config import Config
    from omnidb_server.server import open_owned_store

    home = pathlib.Path(sys.argv[1]); tag = sys.argv[2]; n = int(sys.argv[3])
    try:
        with open_owned_store(Config(home, embedder="hashing",
                                     vector_index="brute")) as st:
            for i in range(n):
                st.remember(f"{tag} row {{i}} cache ttl current")
                time.sleep(0.005)
            print("WROTE", tag, n)
    except Exception as exc:
        print("REFUSED", type(exc).__name__, getattr(exc, "code", "?"))
    """
)


def _script(tmp_path: Path, name: str, body: str) -> Path:
    # %-substitution, not str.format: script bodies contain f-string
    # braces ({tag}, {i}) that format() would try to interpolate.
    path = tmp_path / name
    path.write_text(body.replace("{repo!r}", repr(str(_REPO))), encoding="utf-8")
    return path


def _wait_ready(ready: Path, proc: subprocess.Popen, timeout: float = 30) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if ready.exists():
            return
        if proc.poll() is not None:
            out = proc.stdout.read() if proc.stdout else ""
            raise AssertionError(f"holder exited early rc={proc.returncode}: {out[-400:]}")
        time.sleep(0.05)
    proc.kill()
    raise AssertionError(f"holder never became ready within {timeout}s")


def _run_cli(home: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "OMNIDB_HOME": str(home), "OMNIDB_EMBEDDER": "hashing", "OMNIDB_VECTOR_INDEX": "brute"}
    return subprocess.run(
        [sys.executable, "-m", "omnidb_server.cli", *args],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT,
        env=env,
        cwd=str(_REPO),
    )


def _live_count(home: Path) -> int:
    st = make_store(home)
    try:
        return st.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    finally:
        st.close()


@pytest.fixture()
def holder_script(tmp_path):
    return _script(tmp_path, "holder.py", _HOLDER)


@pytest.fixture()
def second_script(tmp_path):
    return _script(tmp_path, "second.py", _SECOND)


@pytest.fixture()
def reader_script(tmp_path):
    return _script(tmp_path, "reader.py", _READER)


@pytest.fixture()
def writer_script(tmp_path):
    return _script(tmp_path, "writer.py", _WRITER)


def _hold(home: Path, ready: Path, script: Path) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, str(script), str(home), str(ready), "hold"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    _wait_ready(ready, proc)
    return proc


def _kill(proc: subprocess.Popen) -> None:
    proc.kill()
    proc.wait(timeout=10)


# ---------------------------------------------------------------------------
# (1) second owned opener refused typed; holder unaffected
# ---------------------------------------------------------------------------


def test_second_owned_open_refused_typed_while_held(tmp_path, holder_script, second_script):
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    holder = _hold(home, ready, holder_script)
    try:
        out = subprocess.run(
            [sys.executable, str(second_script), str(home)], capture_output=True, text=True, timeout=_TIMEOUT
        )
        assert out.returncode == 0
        assert out.stdout.strip() == "REFUSED StoreError OMN-005"
        assert "Traceback" not in (out.stdout + out.stderr)
        assert holder.poll() is None  # first process unaffected
    finally:
        _kill(holder)
    assert _live_count(home) == 1  # holder's row intact, nothing half-written


def test_cli_owned_command_refused_exit_2_while_held(tmp_path, holder_script):
    """The CLI boundary: a mutating command against a held home exits 2
    with the one-line error — never a traceback, never 'database is
    locked' raw text."""
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    holder = _hold(home, ready, holder_script)
    try:
        refused = _run_cli(home, "remember", "cli probe row")
        assert refused.returncode == 2
        assert "omnidb-server: error:" in refused.stderr
        assert "another process is using" in refused.stderr
        assert "OMN-005" in refused.stderr
        assert "Traceback" not in refused.stderr
        assert "database is locked" not in refused.stderr.lower()
        # read-only diagnostics still work against the held home (WAL)
        stats = _run_cli(home, "stats")
        assert stats.returncode == 0, stats.stderr
        assert '"live": 1' in stats.stdout
    finally:
        _kill(holder)


def test_second_serve_exits_3_while_held(tmp_path, holder_script):
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    holder = _hold(home, ready, holder_script)
    try:
        env = {**os.environ, "OMNIDB_HOME": str(home), "OMNIDB_EMBEDDER": "hashing", "OMNIDB_VECTOR_INDEX": "brute"}
        code = (
            "import sys; sys.path.insert(0, {repo!r}); "
            "from omnidb_server.server import serve; "
            "raise SystemExit(serve())"
        ).replace("{repo!r}", repr(str(_REPO)))
        refused = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=_TIMEOUT, env=env, cwd=str(_REPO)
        )
        assert refused.returncode == 3
        assert "another process is using" in refused.stderr
        assert "Traceback" not in refused.stderr
    finally:
        _kill(holder)


# ---------------------------------------------------------------------------
# (2) lock released on clean exit and on abrupt kill
# ---------------------------------------------------------------------------


def test_lock_released_on_clean_exit(tmp_path, holder_script, second_script):
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    done = subprocess.run(
        [sys.executable, str(holder_script), str(home), str(ready), "exit"],
        capture_output=True,
        text=True,
        timeout=_TIMEOUT,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    out = subprocess.run(
        [sys.executable, str(second_script), str(home)], capture_output=True, text=True, timeout=_TIMEOUT
    )
    assert out.stdout.strip() == "OPENED 1"


def test_lock_released_on_kill(tmp_path, holder_script, second_script):
    """SIGKILL-equivalent: no cleanup runs, the OS drops the advisory
    lock, and the next opener succeeds immediately (no stale brick)."""
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    holder = _hold(home, ready, holder_script)
    _kill(holder)
    out = subprocess.run(
        [sys.executable, str(second_script), str(home)], capture_output=True, text=True, timeout=_TIMEOUT
    )
    assert out.stdout.strip() == "OPENED 1"


def test_lock_released_on_os_exit(tmp_path, second_script):
    """os._exit skips every finally in the child — the lock must still
    free, because it lives in the kernel-side fd table, not in Python."""
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    body = textwrap.dedent(
        """
        import os, pathlib, sys
        sys.path.insert(0, {repo!r})
        from omnidb_server.config import Config
        from omnidb_server.server import open_owned_store
        home = pathlib.Path(sys.argv[1]); ready = pathlib.Path(sys.argv[2])
        with open_owned_store(Config(home, embedder="hashing",
                                     vector_index="brute")) as st:
            st.remember("row before abrupt exit")
            st.flush()
            ready.write_text("ready", encoding="utf-8")
            os._exit(7)
        """
    )
    script = _script(tmp_path, "osexit_holder.py", body)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(home), str(ready)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    _wait_ready(ready, proc)
    proc.wait(timeout=10)
    assert proc.returncode == 7
    out = subprocess.run(
        [sys.executable, str(second_script), str(home)], capture_output=True, text=True, timeout=_TIMEOUT
    )
    assert out.stdout.strip() == "OPENED 1"


# ---------------------------------------------------------------------------
# (3) stale lock file contents are meaningless (advisory lock, not pid file)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        b"this is not a pid at all",
        b"999999",
        b"",
        b"0" * 4096,
    ],
    ids=["garbage", "dead-pid", "empty", "long-zeros"],
)
def test_stale_lock_file_contents_ignored(tmp_path, second_script, payload):
    """A previous era of this scheme bricked POSIX startups after a
    crash (pid-file staleness). The current lock is advisory: whatever
    bytes sit in .lock, an unheld lock opens and a held one refuses —
    contents never enter the decision."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".lock").write_bytes(payload)
    out = subprocess.run(
        [sys.executable, str(second_script), str(home)], capture_output=True, text=True, timeout=_TIMEOUT
    )
    assert out.stdout.strip() == "OPENED 0", out.stdout + out.stderr


# ---------------------------------------------------------------------------
# read-only second process during an owned hold (WAL snapshot)
# ---------------------------------------------------------------------------


def test_readonly_process_reads_while_held(tmp_path, holder_script, reader_script):
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    holder = _hold(home, ready, holder_script)
    try:
        out = subprocess.run(
            [sys.executable, str(reader_script), str(home)], capture_output=True, text=True, timeout=_TIMEOUT
        )
        assert out.returncode == 0, out.stdout + out.stderr
        lines = out.stdout.strip().splitlines()
        assert lines[0] == "READ 1"
        assert "holder row alpha" in lines[1]
    finally:
        _kill(holder)


# ---------------------------------------------------------------------------
# (4) two owned writers race: exactly one wins; loser refuses typed;
#     winner's rows all visible afterwards; no raw 'database is locked'
# ---------------------------------------------------------------------------


def test_two_writers_race_exactly_one_wins(tmp_path, writer_script):
    home = tmp_path / "home"
    st = make_store(home)
    st.remember("seed row cache ttl")
    st.close()

    procs = [
        subprocess.Popen(
            [sys.executable, str(writer_script), str(home), f"w{i}", "30"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for i in range(2)
    ]
    outputs = [p.communicate(timeout=120)[0] for p in procs]

    wrote = [o for o in outputs if o.strip().startswith("WROTE")]
    refused = [o for o in outputs if o.strip().startswith("REFUSED")]
    assert len(wrote) == 1, outputs
    assert len(refused) == 1, outputs
    assert "StoreError OMN-005" in refused[0]
    for out in outputs:
        assert "database is locked" not in out.lower()
        assert "Traceback" not in out
    # winner's 30 rows + the seed, nothing partial from the loser
    assert _live_count(home) == 31


def test_owned_open_in_this_process_refused_while_held(tmp_path, holder_script):
    """Same-process control: the refusal is the lock, not the process
    boundary — in-process open_owned_store raises the identical typed
    error while a child holds the home."""
    from omnidb_server.store import E_CONSTRAINT, StoreError

    home = tmp_path / "home"
    ready = tmp_path / "ready"
    holder = _hold(home, ready, holder_script)
    try:
        with pytest.raises(StoreError) as raised:
            with open_owned_store(Config(home, embedder="hashing", vector_index="brute")):
                pass
        assert raised.value.code == E_CONSTRAINT
        assert "another process is using" in str(raised.value)
    finally:
        _kill(holder)
