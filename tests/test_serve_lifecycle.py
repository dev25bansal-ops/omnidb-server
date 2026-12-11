"""Unit pins for the stdio `serve()` lifecycle (`omnidb_server/server.py`).

The subprocess-level behaviour (lock held for the process's life, second
server refused) is covered by tests/test_concurrent_serve.py. What those
tests cannot reach deterministically is the in-process lifecycle: the
maintenance thread surviving a failing tick, graceful shutdown flushing
and still exiting 0, and the ownership lock being released even when
`store.close()` raises. These tests drive `serve()` in-process with a
stub MCP server and a fake store, so each failure mode is pinned without
processes, signals, or sleeps beyond the maintenance interval itself.
"""
from __future__ import annotations

import threading
import time

import pytest

from omnidb_server import server as srv
from omnidb_server.config import Config


class _FakeStore:
    """The slice of MemoryStore that serve() touches, with knobs to fail."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.embedder = type("E", (), {"name": "hashing-v1"})()
        self.index = type("I", (), {"kind": "brute"})()
        self._cold_start_ms = 0
        self.fail_tick = False
        self.fail_checkpoint = False
        self.fail_flush = False
        self.fail_close = False
        self.tick_calls = 0
        self.checkpoint_calls = 0
        self.flush_calls = 0
        self.closed = False
        self.home = cfg.home

    def _home(self):
        return self.home

    def _live_count(self):
        return 0

    def maintenance_tick(self):
        self.tick_calls += 1
        if self.fail_tick:
            raise RuntimeError("tick boom")

    def checkpoint(self):
        self.checkpoint_calls += 1
        if self.fail_checkpoint:
            raise RuntimeError("checkpoint boom")

    def flush(self):
        self.flush_calls += 1
        if self.fail_flush:
            raise RuntimeError("flush boom")

    def close(self):
        self.closed = True
        if self.fail_close:
            raise RuntimeError("close boom")


class _FakeMcp:
    def __init__(self, on_run=None):
        self._on_run = on_run
        self._mcp_server = type("S", (), {"version": "sdk"})()

    def run(self):
        if self._on_run is not None:
            self._on_run()


def _wait_until(predicate, timeout=10.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return predicate()


@pytest.fixture()
def serve_env(tmp_path, monkeypatch):
    """Point serve()/build_stack at a fake store; restore the interval.

    Also neutralises signal registration for every test using this fixture:
    serve() installs real handlers in the main thread, and an unrestored
    handler pointing at a dead fake store would turn a later Ctrl-C into a
    flush of the fake plus SystemExit(0) instead of KeyboardInterrupt.
    Tests that assert on registration patch signal.signal themselves on
    top of this (monkeypatch stacks; the inner patch wins).
    """
    monkeypatch.setattr(srv, "_MAINTENANCE_INTERVAL_S", 0.05)
    monkeypatch.setattr("signal.signal", lambda sig, handler: handler)
    created: dict = {}

    def fake_build_stack(cfg=None):
        store = _FakeStore(cfg or Config.load(tmp_path))
        created["store"] = store
        return store

    monkeypatch.setattr(srv, "build_stack", fake_build_stack)
    return created


def _run_serve_until_mcp_exits(serve_env, tmp_path, monkeypatch, on_run):
    """Drive serve() with a stub MCP whose run() executes `on_run(store)`."""
    def fake_create_mcp(store):
        return _FakeMcp(on_run=lambda: on_run(store))

    monkeypatch.setattr(srv, "create_mcp", fake_create_mcp)
    return srv.serve(home=tmp_path)


def test_serve_refuses_when_home_lock_held(tmp_path, monkeypatch, capsys):
    """A second serve() returns 3 without building a stack (zero writes)."""
    fd = srv._acquire_home_lock(tmp_path)
    assert not isinstance(fd, OSError)
    built = []
    monkeypatch.setattr(srv, "build_stack", lambda cfg=None: built.append(cfg))
    try:
        rc = srv.serve(home=tmp_path)
    finally:
        srv._release_home_lock(fd)
    assert rc == 3
    assert built == []
    assert not (tmp_path / "omnidb.db").exists()
    assert "another process is using" in capsys.readouterr().err


def test_serve_releases_lock_when_stack_build_fails(tmp_path, monkeypatch):
    """A build failure after locking must not strand the ownership lock."""
    def boom(cfg=None):
        raise RuntimeError("build boom")

    monkeypatch.setattr(srv, "build_stack", boom)
    with pytest.raises(RuntimeError, match="build boom"):
        srv.serve(home=tmp_path)
    fd = srv._acquire_home_lock(tmp_path)
    assert not isinstance(fd, OSError)
    srv._release_home_lock(fd)


def test_serve_maintenance_survives_failing_tick_and_checkpoint(
        tmp_path, serve_env, monkeypatch, capsys):
    """A raising tick/checkpoint is reported and retried, never fatal."""
    observed = {}

    def on_run(store):
        store.fail_tick = True
        store.fail_checkpoint = True
        observed["resilient"] = _wait_until(
            lambda: store.tick_calls >= 3 and store.checkpoint_calls >= 3)

    rc = _run_serve_until_mcp_exits(serve_env, tmp_path, monkeypatch, on_run)
    assert rc == 0
    assert observed["resilient"] is True
    err = capsys.readouterr().err
    assert "maintenance tick failed" in err
    assert "WAL checkpoint failed" in err


def test_serve_graceful_shutdown_flushes_and_exits_zero(
        tmp_path, serve_env, monkeypatch):
    """The registered signal handler flushes, then exits 0 via SystemExit."""
    registered = {}

    def fake_signal(sig, handler):
        registered[sig] = handler

    monkeypatch.setattr("signal.signal", fake_signal)
    import signal as signal_mod
    outcome = {}

    def on_run(store):
        handler = registered[signal_mod.SIGTERM]
        try:
            handler(signal_mod.SIGTERM, None)
        except SystemExit as exc:
            outcome["code"] = exc.code

    rc = _run_serve_until_mcp_exits(serve_env, tmp_path, monkeypatch, on_run)
    # The stub MCP swallows the handler's SystemExit, so serve() returns 0
    # through its normal finally-path; the handler itself must have raised
    # SystemExit(0) after exactly one flush.
    assert rc == 0
    assert outcome["code"] == 0
    assert serve_env["store"].flush_calls == 1


def test_serve_shutdown_flush_failure_still_exits_zero(
        tmp_path, serve_env, monkeypatch, capsys):
    """A flush failure during shutdown is reported, not turned into a crash."""
    registered = {}

    def fake_signal(sig, handler):
        registered[sig] = handler

    monkeypatch.setattr("signal.signal", fake_signal)
    import signal as signal_mod
    outcome = {}

    def on_run(store):
        store.fail_flush = True
        try:
            registered[signal_mod.SIGINT](signal_mod.SIGINT, None)
        except SystemExit as exc:
            outcome["code"] = exc.code

    rc = _run_serve_until_mcp_exits(serve_env, tmp_path, monkeypatch, on_run)
    assert rc == 0
    assert outcome["code"] == 0
    assert "flush during shutdown failed" in capsys.readouterr().err


def test_serve_releases_lock_even_when_close_raises(
        tmp_path, serve_env, monkeypatch):
    """AUDIT-I20: lock release lives in its own finally, below close()."""
    def on_run(store):
        store.fail_close = True

    monkeypatch.setattr(
        srv, "create_mcp", lambda store: _FakeMcp(on_run=lambda: on_run(store)))
    with pytest.raises(RuntimeError, match="close boom"):
        srv.serve(home=tmp_path)
    fd = srv._acquire_home_lock(tmp_path)
    assert not isinstance(fd, OSError)
    srv._release_home_lock(fd)


def test_serve_registers_both_shutdown_signals(tmp_path, serve_env, monkeypatch):
    registered = {}
    monkeypatch.setattr(
        "signal.signal", lambda sig, handler: registered.__setitem__(sig, handler))
    import signal as signal_mod

    rc = _run_serve_until_mcp_exits(
        serve_env, tmp_path, monkeypatch, lambda store: None)
    assert rc == 0
    assert signal_mod.SIGTERM in registered
    assert signal_mod.SIGINT in registered
    assert registered[signal_mod.SIGTERM] is registered[signal_mod.SIGINT]


def test_serve_tolerates_signal_registration_failure(
        tmp_path, serve_env, monkeypatch):
    """signal.signal raising (non-main thread) must not abort startup."""
    def refusing_signal(sig, handler):
        raise ValueError("signal only works in main thread")

    monkeypatch.setattr("signal.signal", refusing_signal)
    rc = _run_serve_until_mcp_exits(
        serve_env, tmp_path, monkeypatch, lambda store: None)
    assert rc == 0


def test_release_home_lock_swallows_bad_fd(tmp_path):
    """Releasing twice (or an invalid fd) is a no-op, never an error."""
    srv._release_home_lock(-1)
    fd = srv._acquire_home_lock(tmp_path)
    assert not isinstance(fd, OSError)
    srv._release_home_lock(fd)
    srv._release_home_lock(fd)  # double release: the OS error is swallowed
    fd2 = srv._acquire_home_lock(tmp_path)
    assert not isinstance(fd2, OSError)
    srv._release_home_lock(fd2)


def test_maintenance_thread_is_daemon_and_stopped_on_exit(
        tmp_path, serve_env, monkeypatch):
    """The loop thread must not outlive serve() (daemon + stop event set)."""
    def on_run(store):
        assert _wait_until(
            lambda: any(t.name == "store-maintenance" and t.is_alive()
                        and t.daemon
                        for t in threading.enumerate()))

    rc = _run_serve_until_mcp_exits(serve_env, tmp_path, monkeypatch, on_run)
    assert rc == 0
    # Threads that were alive before the test may legitimately exit during
    # it (their own stop events wake them); the invariant is only that no
    # maintenance thread this serve() started survives it.
    assert _wait_until(
        lambda: not any(t.name == "store-maintenance" and t.is_alive()
                        for t in threading.enumerate()))
