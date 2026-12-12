from __future__ import annotations

import functools
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

from .config import Config
from .db import SCHEMA_VERSION, get_meta, set_meta
from .embeddings import Embedder
from .entities import extract_entities
from .labels import DEFAULT_LABEL, EDGE_LABEL_PRESETS
from .tenancy import DEFAULT_TENANT, index_name, validate_tenant_id
from .validation import validate_content, validate_trigger_patterns

if TYPE_CHECKING:
    from .vector_index import BruteForceIndex, HnswlibIndex

_KINDS = ("episodic", "semantic", "procedural")
_SELECTIVE = "deleted_ms IS NULL AND superseded_by IS NULL"

# The FTS5 tokenizer for per-tenant tables. Identical to the tokenizer the
# shared `memory_fts` used, and to `tenant_schema._TOKENIZER`: changing it
# would re-tokenize the corpus and change every lexical score, so the three must
# move together or not at all.
_TENANT_FTS_TOKENIZER = "porter unicode61"
_SQL_FIRST_WORD = re.compile(r"^\s*([a-zA-Z]+)")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

# AUDIT-I05: wall-clock ceiling for one `search` execution and the byte cap
# on materialized result cells (str cells measured in characters; other
# cells charged a fixed 8-byte approximation).
_QUERY_WALL_CLOCK_LIMIT_S = 5.0
_QUERY_RESULT_BYTES_LIMIT = 32 * 1024 * 1024

# AUDIT-I13: ceiling on the ids fetched/encoded per recovery batch; the
# effective batch is min(this, the connection's variable limit - 2).
_RECONCILE_BATCH_CAP = 500

# BUG-A1-08: one batching policy for every `id IN (...)` site. The cap bounds
# the work per statement; the reserve covers parameters a caller binds *beside*
# the id list (remember_many binds a timestamp, forget_many binds one
# deleted_ms, reconcile binds none).
_ID_BATCH_CAP = 500
_ID_BIND_RESERVE = 4

# Graph-leg caps (ADR-08 / W3-3). Safety caps, not tuning knobs, so they are
# module constants the way _RECONCILE_BATCH_CAP is; the operator-facing knobs
# live on Config.
_GRAPH_MAX_DEPTH = 4          # config default 2
_GRAPH_MAX_BUDGET = 8192      # config default derived from k
_GRAPH_MAX_NODES = 2048       # ceiling on the fenced vertex set
_GRAPH_MAX_EDGES_PER_PROBE = 512   # rows one directed probe may return


def _id_chunks(ids: list[int], batch: int) -> Iterator[list[int]]:
    """Split `ids` into chunks of at most `batch` elements.

    BUG-A1-08 (checklist 10): SQLite caps bound parameters per statement
    (SQLITE_LIMIT_VARIABLE_NUMBER, 32766 on stock builds), so every
    ``id IN (...)`` site must batch. This is the one place the slicing
    happens; ``MemoryStore._id_batch`` is the one place the chunk size is
    derived from the connection's limit. Extracting both keeps the
    arithmetic in a single helper instead of re-derived per call site.

    A ``batch`` of 0 (or less) is floored to 1 rather than raising or
    looping forever: a caller computing the size must never be able to turn
    a large delete into a silent no-op via ``range(0, n, 0)``. An empty
    input yields nothing, which is what every call site already assumed.
    """
    size = max(int(batch), 1)
    for start in range(0, len(ids), size):
        yield ids[start:start + size]

# Error codes follow the design doc's OMN-* table (extended where the spec was silent)
E_INTERNAL = "OMN-000"
E_TYPE = "OMN-002"
E_TABLE_NOT_FOUND = "OMN-003"
E_COLUMN_NOT_FOUND = "OMN-004"
E_CONSTRAINT = "OMN-005"
E_VECTOR_DIM_MISMATCH = "OMN-006"
E_TIMEOUT = "OMN-011"
E_CONSOLIDATION_FAILED = "OMN-013"
E_READ_ONLY = "OMN-020"
E_NOT_FOUND = "OMN-021"


class StoreError(RuntimeError):
    def __init__(self, message: str, code: str = E_INTERNAL):
        super().__init__(f"[{code}] {message}")
        self.code = code


def _row_to_dict(row: sqlite3.Row) -> dict:
    return dict(row)


def _require_int_id(value, what: str) -> int:
    """Exact-integer check for a caller-supplied memory id.

    ``int()`` alone silently rewrites the id: ``int("2")`` succeeds,
    ``int(2.5)`` truncates, and ``int(True)`` is 1 — so a string/float/bool
    endpoint acts on the coerced memory instead of failing. Require a real
    int (bool excluded, since bool is an int subclass) and raise E_TYPE.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise StoreError(f"{what} must be an integer memory id", E_TYPE)
    return value


def _require_int_param(value, what: str) -> int:
    """Exact-integer check for a caller-supplied numeric parameter.

    Same rule as _require_int_id (``int()`` coerces "1"/1.9/True silently),
    worded for parameters like max_hops/as_of rather than memory ids.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise StoreError(f"{what} must be an integer", E_TYPE)
    return value


def _require_finite_score(value, what: str = "min_score") -> float:
    """min_score is float-domain: ints and floats pass (JSON clients send
    0.5), but bool/str reject instead of float() coercing them, and
    NaN/inf reject instead of silently filtering every row out."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StoreError(f"{what} must be a finite number", E_TYPE)
    score = float(value)
    if not math.isfinite(score):
        raise StoreError(f"{what} must be a finite number", E_TYPE)
    return score


def _optional_int_field(item: dict, field: str) -> int | None:
    """Exact-integer check for an optional caller-supplied numeric field.

    Same rule as _require_int_id, but None (field omitted or explicitly
    None) stays None so the caller applies its default. The old
    ``int(item.get(field) or default)`` coerced strings/floats/bools
    silently and also rewrote a legitimate 0 to the default.
    """
    value = item.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise StoreError(f"{field} must be an integer", E_TYPE)
    return value


def _with_took(result: dict, t0: float) -> dict:
    result["took_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return result


def _commit_or_rollback(conn: sqlite3.Connection, exc: sqlite3.Error) -> StoreError:
    """Roll back the open transaction and translate the sqlite error onto the
    OMN-* taxonomy. A failed write must never leave partial rows for a later,
    unrelated commit to pick up (BUG-03)."""
    try:
        conn.rollback()
    except sqlite3.Error:
        pass  # connection already closed (close raced the write); nothing to roll back
    code = E_CONSTRAINT if isinstance(exc, sqlite3.IntegrityError) else E_INTERNAL
    return StoreError(f"write failed: {exc}", code)


def _lock_owned_by_caller(store) -> bool:
    """True when the calling thread already holds the store's op lock
    (nesting depth >= 1). ``RLock._is_owned`` is a CPython private with no
    typeshed stub, so the probe lives here on an untyped receiver rather
    than minting a ``type: ignore`` at every call site (gate + checkpoint)."""
    return bool(store._op_lock._is_owned())


def _serialized(method):
    """Run a store operation under the store-wide reentrant lock.

    The MCP server executes tool bodies concurrently on anyio worker threads
    against one shared sqlite3.Connection (BUG-02): `search` mutates
    connection-global state (authorizer, progress handler), and the batch id
    read-back assumes no interleaved inserts. Serializing at the store boundary
    makes every tool atomic with respect to the others; the reentrancy lets
    delegating methods (remember -> remember_many, flush -> checkpoint) nest.

    This is also where a `tenant` keyword argument is validated (audit C3).
    `_serialized` is the single choke point every public store method passes
    through, so validating here means the guarantee cannot be forgotten by the
    next method someone adds — whereas validating inside `remember_many` alone
    would leave `forget`, `get` and the rest trusting their callers. Nested calls
    re-validate, which is cheap and harmless: `validate_tenant_id` is a length
    check and a set difference.
    """
    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        # close() itself must stay callable after closing (exactly-once
        # no-op), so the closed-gate exempts it by identity. The gate
        # tracks lock nesting depth: the outermost call on this thread
        # (depth 0 -> 1) is where a closed store is refused; nested calls
        # (remember -> remember_many, close -> flush) are continuations of
        # an operation already admitted and must not trip it. A thread
        # that was blocked on the lock while close() ran arrives at depth
        # 0 after _closed is set and is refused typed.
        owns = _lock_owned_by_caller(self)
        if (getattr(method, "__name__", None) != "close"
                and not owns
                and getattr(self, "_closed", False)):
            raise StoreError("store is closed", E_CONSTRAINT)
        tenant = kwargs.get("tenant")
        if tenant is not None:
            validate_tenant_id(tenant)
        with self._op_lock:
            # Re-check after acquiring: a thread that passed the entry
            # check above while the store was open may have blocked here
            # while close() ran to completion (conn closed). Without this
            # it would proceed into method() and touch the dead connection
            # raw. Nested calls (owns at entry) are continuations of an
            # admitted operation -- close()->flush() legitimately runs
            # with _closed already set but the conn still open.
            if (getattr(method, "__name__", None) != "close"
                    and not owns
                    and getattr(self, "_closed", False)):
                raise StoreError("store is closed", E_CONSTRAINT)
            return method(self, *args, **kwargs)
    return wrapper


def _record_query(store: "MemoryStore", kind: str, query: str,
                  result_count: int, took_ms: float, agent_id: str | None,
                  tenant: str = "default", commit: bool = True) -> None:
    """Insert a query-log row; opt-in via cfg.query_log (ARCH-03: the flag is
    plain instance state, not a module-level id(conn) set). Every
    ``query_retention_rows`` inserts the table is pruned to the newest rows
    (PERF-05) so a busy logged server cannot grow the home without bound.

    `tenant` is written explicitly. The column was added by migration 4 but
    this INSERT omitted it, so every logged row silently took the 'default'
    value: a recall issued by `acme` was recorded as `default`'s, which made
    per-tenant query attribution impossible, left `query-log` dumping every
    tenant's verbatim query text, and meant no tenant's query history could
    ever be erased (audit C15/R8)."""
    if not store._query_log_enabled:
        return
    try:
        store.conn.execute(
            "INSERT INTO queries(agent_id, kind, query, result_count, took_ms, "
            "created_ms, tenant_id) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (agent_id, kind, query, result_count, took_ms,
             int(time.time() * 1000), tenant),
        )
        store._query_inserts += 1
        max_rows = store.cfg.query_retention_rows
        if max_rows > 0 and store._query_inserts % max(64, max_rows // 4) == 0:
            store.conn.execute(
                "DELETE FROM queries WHERE id NOT IN "
                "(SELECT id FROM queries ORDER BY id DESC LIMIT ?)",
                (max_rows,),
            )
        if commit:
            store.conn.commit()
    except sqlite3.Error:
        pass


def _iso(ms: int | None) -> str | None:
    if ms is None:
        return None
    return datetime.fromtimestamp(ms / 1000.0, tz=timezone.utc).isoformat()


def _check_cold_start_budget(cold_start_ms: float) -> None:
    """One-shot env gate: warn to stderr if cold start exceeds OMNIDB_COLD_START_BUDGET_MS.

    No fail mode — this is an observability tripwire, not a hard limit. The
    warning prints exactly once per process (the caller invokes this from
    MemoryStore.__init__ only).
    """
    raw = os.environ.get("OMNIDB_COLD_START_BUDGET_MS")
    if not raw:
        return
    try:
        budget = int(raw)
    except ValueError:
        return
    if cold_start_ms > budget:
        print(
            f"omnidb-server: cold start {cold_start_ms:.2f}ms exceeds budget "
            f"OMNIDB_COLD_START_BUDGET_MS={budget}ms",
            file=sys.stderr,
        )


def _as_router(index, home):
    """Accept either a backend or a router and return a router.

    ADR-08 / W3-3. Production goes through `open_vector_index`, which returns a
    router; this covers the other doors — a backup restore, and unit tests that
    build a backend directly to exercise its own semantics. Wrapping keeps them
    working rather than making every call site defend against both shapes.
    """
    from .vector_index import MultiTenantIndexRouter

    if isinstance(index, MultiTenantIndexRouter):
        return index
    return MultiTenantIndexRouter.single(index, home)


class MemoryStore:
    def __init__(self, conn: sqlite3.Connection, embedder: Embedder,
                 index: "HnswlibIndex | BruteForceIndex", cfg: Config,
                 now_fn=time.time, read_only: bool = False):
        # t0 must precede any IO so cold_start_ms reflects the full open path
        # (consistency check, index recovery, meta writes) the first time stats()
        # is queried. Subsequent stats() calls return the cached value.
        t0 = time.perf_counter()
        self._op_lock = threading.RLock()
        self.conn = conn
        self.embedder = embedder
        # ADR-08 / W3-3: every tenant's vectors live in their own sidecar, so
        # the store holds a per-tenant router rather than a single backend.
        #
        # A bare backend passed in is wrapped in a single-tenant router over the
        # same file, so the ~19 index call sites below need one shape rather
        # than two. That matters for the public Python API and for unit tests
        # that construct a backend to exercise its own semantics: wrapping keeps
        # them working rather than making every call site defend against both.
        self.index = _as_router(index, self._home())
        self.cfg = cfg
        self.now_fn = now_fn
        # AUDIT-I02: a read-only diagnostic store performs zero persistence:
        # no recovery, no meta writes, no flush on close.
        self._read_only = read_only
        self._closed = False
        # Why this store's index is not the persisted one, when it is not.
        # The read-only opener falls back to a freshly built empty index after a
        # corrupt sidecar, which used to report itself as a healthy count-0
        # index against a non-zero live count — dense recall then silently
        # returned nothing (audit C6, the ARCH-04 false-clean class). Carrying
        # the reason here lets `stats` state the divergence in the payload
        # instead of only on stderr, so a caller that cannot see stderr can
        # still tell an empty home from a broken index.
        self.index_degraded_reason: str | None = None
        # Provenance for the unified surface: which ids the graph leg last
        # surfaced during recall, so query() can annotate without a second run.
        self.graph_leg_last: list[int] = []
        # AUDIT-I05: the budget is VM instructions, not progress callbacks;
        # the handler divides it by its callback interval below.
        self.max_query_steps = 5_000_000
        self._pending_ops = 0
        self._last_persist_at = now_fn()
        # AUDIT-I16: monotonic clock for the idle persistence deadline;
        # now_fn() is wall time and is also used by scoring.
        self._last_persist_mono = time.monotonic()
        self._last_flush_s = 0.0  # PERF-01: scales the time-trigger interval
        self._query_log_enabled = bool(cfg.query_log) and not read_only
        self._query_inserts = 0
        # AUDIT-I01: ids whose committed content may not match the indexed
        # vector (crash between the DB commit and the sidecar persist).
        # Persisted in `meta` inside the same transaction as the content
        # UPDATE, so any interruption boundary re-embeds the committed row.
        self._pending_reembed: set[int] = set(
            int(i) for i in json.loads(get_meta(conn, "pending_reembed") or "[]")
        )
        self._check_consistency()
        if not read_only:
            self._recover_index_state()
            set_meta(conn, "schema_version", str(SCHEMA_VERSION))
            set_meta(conn, "embedder", embedder.name)
            set_meta(conn, "vec_dim", str(embedder.dim))
            # ADR-08 / W3-3: persist the *backend* name, not the router's
            # display label. `kind` is "multi" until a backend exists, and
            # vec_kind is read back on the next open to pick one.
            set_meta(conn, "vec_kind",
                     getattr(index, "configured_kind", index.kind))
        self._cold_start_ms = round((time.perf_counter() - t0) * 1000, 2)
        _check_cold_start_budget(self._cold_start_ms)

    # -- consistency / recovery -------------------------------------------

    def _check_consistency(self) -> None:
        stored_name = get_meta(self.conn, "embedder")
        stored_dim = get_meta(self.conn, "vec_dim")
        if stored_name is not None and stored_name != self.embedder.name:
            raise StoreError(
                f'database was built with embedder "{stored_name}" but '
                f'"{self.embedder.name}" is configured; set OMNIDB_EMBEDDER='
                f"{stored_name} (or start a fresh home directory)",
                E_VECTOR_DIM_MISMATCH,
            )
        if stored_dim is not None and int(stored_dim) != self.embedder.dim:
            raise StoreError(
                f"vector dimension mismatch: database has {stored_dim}, "
                f"embedder produces {self.embedder.dim}",
                E_VECTOR_DIM_MISMATCH,
            )

    def _live_count(self) -> int:
        return int(self.conn.execute(
            f"SELECT COUNT(*) FROM memories WHERE {_SELECTIVE}"
        ).fetchone()[0])

    def _recover_index_state(self) -> None:
        """Cheap open path: full reconciliation only when a crash window is
        suspected (dirty flag set, or sidecar/DB counts disagree), and a full
        rebuild only when scheduled compaction is due."""
        if get_meta(self.conn, "compaction_due") == "1":
            self.rebuild_index(reason="scheduled compaction")
            return
        # AUDIT-I03: an interrupted re-embed leaves the sidecar's generation
        # unattributable (a same-dimension model swap is undetectable by the
        # consistency checks), so rebuild vectors from the rows — the source
        # of truth — under the stored identity before serving.
        if get_meta(self.conn, "reembed_pending") is not None:
            self.rebuild_index(reason="interrupted re-embed recovery")
            # The rebuilt generation now matches the stored identity; the
            # marker must not force a rebuild on every subsequent open.
            self.conn.execute("DELETE FROM meta WHERE key = 'reembed_pending'")
            self.conn.commit()
            return
        dirty = get_meta(self.conn, "index_dirty") == "1"
        # ADR-08 / W3-3: backends are lazy, so `active_count()` is 0 on a home
        # whose indexes have not been read yet. Comparing that against the live
        # row count would make every open look like drift and reconcile the
        # whole home every start — so when no index has been loaded, the
        # question is answered from the sidecars on disk instead: a file that
        # disagrees with the rows is the crash window this exists to heal, and
        # a file that is absent entirely is sidecar loss, which reconciliation
        # also rebuilds. Only a home with neither is genuinely clean.
        loaded = self._index_backends_loaded()
        if not dirty and not self._pending_reembed:
            if not loaded:
                if not self._sidecars_present() and self._live_count() > 0:
                    # Rows exist but no index file does: lost sidecar.
                    pass
                elif not self._sidecars_present() and self._live_count() == 0:
                    return
                elif self._index_matches_rows():
                    return
            elif self.index.active_count() == self._live_count():
                return
        t0 = time.perf_counter()
        self._reconcile_index()
        set_meta(self.conn, "reconciled_at", _iso(int(time.time() * 1000)) or "")
        set_meta(self.conn, "reconciled_ms", f"{(time.perf_counter() - t0) * 1000:.1f}")

    def _sidecars_present(self) -> bool:
        """Whether any tenant's vector sidecar exists on disk."""
        home = self._home()
        return any(home.glob("tenant-*.npz")) or any(home.glob("tenant-*.hnsw"))

    def _index_backends_loaded(self) -> bool:
        """Whether any tenant's index has actually been read in.

        ADR-08 / W3-3. The router constructs backends lazily, so this is false
        on a clean open — which is why the reconciliation guard cannot ask the
        router for a count and believe the answer.
        """
        tenants = getattr(self.index, "tenants", None)
        return bool(tenants()) if callable(tenants) else True

    def _index_matches_rows(self) -> bool:
        """Whether every tenant's sidecar already holds its live rows.

        Read through the router so each tenant is compared against its own rows;
        a whole-home total would hide one tenant being short behind another's
        surplus.
        """
        for tenant in self._tenants_with_rows():
            if self.index.indexed_ids(tenant) != self._live_ids_for(tenant):
                return False
        return True
    def _live_ids_for(self, tenant: str) -> set[int]:
        return {
            int(r["id"]) for r in self.conn.execute(
                f"SELECT id FROM memories WHERE {_SELECTIVE} AND tenant_id = ?",
                (tenant,))
        }

    def _reconcile_index(self) -> None:
        """Self-heal crash windows between the DB commit and index persist:
        re-embed live rows missing from the index, drop entries whose rows are
        gone. Also rebuilds fully if the sidecar file was deleted.

        AUDIT-I01: membership alone cannot see a same-ID content revision,
        so ids recorded in `pending_reembed` are re-embedded too.
        AUDIT-I13: fetch/encode/remove run in bounded batches so a lost
        sidecar cannot materialize the whole home in one query.

        ADR-08 / W3-3: the comparison is per-tenant. With one sidecar per tenant
        a whole-home diff would treat every *other* tenant's rows as stale when
        rebuilding one tenant's index, and remove them from it.
        """
        self._mark_dirty()
        for tenant in self._tenants_with_rows():
            live = {
                int(r["id"])
                for r in self.conn.execute(
                    f"SELECT id FROM memories WHERE {_SELECTIVE} "
                    f"AND tenant_id = ?", (tenant,))
            }
            indexed = self.index.indexed_ids(tenant)
            missing = sorted((live - indexed)
                             | (self._pending_reembed & live))
            stale = sorted(indexed - live)
            for part in _id_chunks(missing, self._id_batch()):
                placeholders = ",".join("?" * len(part))
                rows = self.conn.execute(
                    f"SELECT id, content FROM memories WHERE id IN ({placeholders})",
                    part,
                ).fetchall()
                vectors = self.embedder.encode([r["content"] for r in rows])
                self.index.add([int(r["id"]) for r in rows], vectors, tenant)
            for part in _id_chunks(stale, self._id_batch()):
                self.index.remove(part, tenant)
        self._persist_index()

    def _tenants_with_rows(self) -> list[str]:
        """Every tenant owning at least one live row, sorted for stable output."""
        return [r[0] for r in self.conn.execute(
            f"SELECT DISTINCT tenant_id FROM memories WHERE {_SELECTIVE} "
            f"ORDER BY tenant_id")]

    def _id_batch(self) -> int:
        """The largest id list this connection can bind in one statement.

        SQLite caps bound parameters per statement (SQLITE_LIMIT_VARIABLE_NUMBER,
        32766 on stock builds), so every ``id IN (...)`` site must batch. The
        reserve covers the extra parameters each caller binds alongside the id
        list; the cap bounds the work per statement.

        BUG-A1-08: forget_many and purge built an unbounded placeholder list, so
        a home with more than the limit's worth of rows could not be purged at
        all and forget_many failed for any caller passing more ids than the
        limit. One helper, one place to get the arithmetic right.

        The ceiling is ``min(_ID_BATCH_CAP, _RECONCILE_BATCH_CAP)`` so the
        existing ``_RECONCILE_BATCH_CAP`` seam keeps working: AUDIT-I13's own
        test monkeypatches that constant to 2 to prove recovery batches, and
        introducing a second, independent cap silently disabled it.
        """
        return max(1, min(_ID_BATCH_CAP, _RECONCILE_BATCH_CAP,
                          self.conn.getlimit(
                              sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER)
                          - _ID_BIND_RESERVE))

    # -- persistence plumbing ----------------------------------------------

    def _mark_dirty(self) -> None:
        if self._read_only:
            return
        set_meta(self.conn, "index_dirty", "1")

    def _persist_index(self) -> None:
        if self._read_only:
            return
        self.index.persist()
        set_meta(self.conn, "index_dirty", "0")
        # AUDIT-I01: the revision queue clears only after vectors are durable.
        self._pending_reembed.clear()
        set_meta(self.conn, "pending_reembed", "[]")
        self._pending_ops = 0
        self._last_persist_at = self.now_fn()
        self._last_persist_mono = time.monotonic()

    def _maybe_persist(self) -> None:
        if self._pending_ops == 0:
            return
        elapsed = self.now_fn() - self._last_persist_at
        # PERF-01: a sidecar persist is a full O(N) dump, so the time trigger
        # must not fire per slow write. It now needs persist_min_ops pending
        # ops AND an interval that scales with the last flush's own duration.
        # AUDIT-I18: this cost control applies only to the elapsed-time
        # trigger; the operation-count and maximum-age limits deliberately
        # override it to bound reconstruction work and dirty-vector age.
        interval = max(self.cfg.persist_every_s,
                       self._FLUSH_COST_MULTIPLIER * self._last_flush_s)
        if (self._pending_ops >= self.cfg.persist_every_ops
                or (self._pending_ops >= self.cfg.persist_min_ops
                    and elapsed >= interval)
                or elapsed >= self.cfg.persist_max_s):
            self.flush()

    _FLUSH_COST_MULTIPLIER = 4.0

    def _after_commit(self, apply_index, n_ops: int,
                      compaction: bool = False) -> None:
        """The post-commit half of every write path, in exactly one place
        (ARCH-02): the dirty flag is set FIRST — a crash during the index
        mutation must leave `index_dirty=1` so the open path reconciles —
        then the index mutation, then optional compaction scheduling, then
        the debounced sidecar persist. Callers do SQL + commit (via
        `_commit_or_rollback`) and hand this the index mutation."""
        self._mark_dirty()
        apply_index()
        if compaction:
            self._schedule_compaction_if_needed()
        self._pending_ops += n_ops
        self._maybe_persist()

    @_serialized
    def flush(self) -> None:
        """Force-persist the vector sidecar and checkpoint the WAL."""
        t0 = time.perf_counter()
        self._persist_index()
        self.checkpoint()
        self._last_flush_s = time.perf_counter() - t0

    def checkpoint(self) -> None:
        """PASSIVE WAL checkpoint; tolerated when a concurrent reader blocks it."""
        owns = _lock_owned_by_caller(self)
        with self._op_lock:
            # Bare (not @_serialized): same post-acquire closed re-check as
            # the gate. A nested checkpoint under flush() during close()
            # (owns at entry, conn still open) proceeds; an outermost one
            # arriving after close fails typed, never raw on the dead conn.
            if not owns and getattr(self, "_closed", False):
                raise StoreError("store is closed", E_CONSTRAINT)
            try:
                self.conn.execute("PRAGMA wal_checkpoint(PASSIVE)")
            except sqlite3.OperationalError:
                pass  # a concurrent reader can legitimately block a checkpoint

    @_serialized
    def maintenance_tick(self) -> None:
        """AUDIT-I16: enforce the idle persistence deadline.

        The write-path `_maybe_persist` only runs after an indexed mutation,
        so a dirty sidecar could sit indefinitely after the final operation.
        The server's background loop calls this on a fixed cadence; it flushes
        when the durability ceiling (`persist_max_s`) has elapsed on monotonic
        time and does nothing when the store is already clean."""
        if self._pending_ops == 0 and not self._pending_reembed:
            return
        if time.monotonic() - self._last_persist_mono >= self.cfg.persist_max_s:
            self.flush()

    @contextmanager
    def locked(self, *, refuse_closed: bool = False):
        """Serialize a compound multi-step operation against concurrent tool
        calls. Public methods already lock individually; use this only for
        sequences that must not interleave (e.g. consolidation's snapshot and
        mark phases, which touch conn outside store methods).

        refuse_closed=True (consolidation's long compound run): re-check
        ``_closed`` after acquiring, keyed on entry ownership like the
        @_serialized gate — so a run that blocked while close() completed
        fails typed instead of touching the dead conn raw, while a nested
        caller (already admitted) proceeds. Backup's default False keeps
        its existing behavior (a closed store's conn raises raw, caught by
        backup's caller) — changing it is out of this fix's scope."""
        owns = _lock_owned_by_caller(self)
        with self._op_lock:
            if (refuse_closed and not owns
                    and getattr(self, "_closed", False)):
                raise StoreError("store is closed", E_CONSTRAINT)
            yield

    # -- writes ------------------------------------------------------------

    @_serialized
    def remember(self, content: str, kind: str = "semantic",
                 metadata: dict | None = None,
                 links: list[dict] | None = None,
                 agent_id: str | None = None,
                 trigger_patterns: list[str] | None = None,
                 created_ms: int | None = None,
                 access_count: int | None = None,
                 _explicit_id: int | None = None,
                 tenant: str = "default") -> dict:
        # Single-item path is a one-liner on top of the batch path. The
        # batch path is what makes bulk import (and high-throughput
        # ingestion) viable — one commit, one embed call, one persist.
        results = self.remember_many([{
            "content": content,
            "kind": kind,
            "metadata": metadata,
            "links": links,
            "agent_id": agent_id,
            "trigger_patterns": trigger_patterns,
            "created_ms": created_ms,
            "access_count": access_count,
            "_explicit_id": _explicit_id,
            "tenant": tenant,
        }])
        return results[0]

    @_serialized
    def remember_many(self, items: list[dict]) -> list[dict]:
        """Persist many memories in a single transaction (J-09).

        Each item is a dict with the same kwargs remember() accepts. The
        whole batch shares one embedder call and one SQL transaction, with
        per-row INSERTs capturing their assigned ids. Sidecar persistence is
        debounced. Returns the new ids in the same order.
        """
        if not items:
            return []
        t0 = time.perf_counter()
        now_ms = int(self.now_fn() * 1000)
        kinds: list[str] = []
        contents: list[str] = []
        metadatas: list[str] = []
        agent_ids: list[str | None] = []
        trigger_patterns_list: list[str | None] = []
        created_mses: list[int] = []
        access_counts: list[int] = []
        explicit_ids: list[int | None] = []
        tenants: list[str] = []
        prepared_links: list[list[tuple[int, str]]] = []

        for item in items:
            kind = item.get("kind", "semantic")
            if kind not in _KINDS:
                raise StoreError(f"kind must be one of {_KINDS}", E_TYPE)
            content = item["content"]
            # AUDIT-I21: one shared content policy across create/update/import.
            try:
                validate_content(content, self.cfg.max_content_chars)
            except TypeError as exc:
                raise StoreError(str(exc), E_TYPE) from exc
            except ValueError as exc:
                # SEC-04: bound one call's blast radius on DB, FTS and embedder
                raise StoreError(str(exc), E_CONSTRAINT) from exc
            kinds.append(kind)
            contents.append(content)
            # Entity extraction (entities.py): fill metadata["entities"] from
            # the content unless the caller supplied their own or the config
            # disables it. Pure/offline; a caller-supplied value always wins
            # (their taxonomy beats our heuristic).
            meta = item.get("metadata") or {}
            if self.cfg.extract_entities and "entities" not in meta:
                found = extract_entities(content)
                if found:
                    meta = {**meta, "entities": found}
            item = {**item, "metadata": meta}
            try:
                metadatas.append(json.dumps(item.get("metadata") or {}))
            except TypeError as exc:
                # QA-02: metadata must be JSON-serializable; fail typed, early
                raise StoreError(
                    f"metadata must be JSON-serializable: {exc}", E_TYPE
                ) from exc
            agent_ids.append(item.get("agent_id"))
            patterns = item.get("trigger_patterns")
            if patterns is not None:
                # AUDIT-I06: admission bounds — a stored pattern must be a
                # list of bounded strings before it can ever reach the matcher.
                try:
                    validate_trigger_patterns(patterns)
                except TypeError as exc:
                    raise StoreError(str(exc), E_TYPE) from exc
                except ValueError as exc:
                    raise StoreError(str(exc), E_CONSTRAINT) from exc
            trigger_patterns_list.append(
                json.dumps(patterns) if patterns is not None else None
            )
            created = _optional_int_field(item, "created_ms")
            created_mses.append(now_ms if created is None else created)
            access = _optional_int_field(item, "access_count")
            access_counts.append(0 if access is None else access)
            explicit = _optional_int_field(item, "_explicit_id")
            explicit_ids.append(explicit)
            # ADR-08: the tenant is validated below, at the store boundary. The
            # auth layer validates too, but the store is what every other caller
            # (CLI --tenant, skills, the public Python API) reaches first, so it
            # validates rather than assuming (audit C3). The default keeps
            # single-tenant deployments and every pre-tenant caller working
            # unchanged.
            tenant = str(item.get("tenant") or "default")
            validate_tenant_id(tenant)
            tenants.append(tenant)
            prepared_links.append(self._validate_links(
                item.get("links") or [], tenant=tenants[-1]))

        vectors = self.embedder.encode(contents)

        # Build the per-row INSERT statement. Always-on columns first
        # (kind, content, metadata, created_ms, access_count, tenant_id); v2
        # columns (agent_id, trigger_patterns) and explicit id are per row.
        base_columns = ["kind", "content", "metadata", "created_ms",
                        "access_count", "tenant_id"]
        per_row_extra: list[list[tuple[str, object]]] = []
        for i in range(len(items)):
            extras: list[tuple[str, object]] = []
            agent_id_i = agent_ids[i]
            if agent_id_i is not None:
                extras.append(("agent_id", agent_id_i))
            patterns_i = trigger_patterns_list[i]
            if patterns_i is not None:
                extras.append(("trigger_patterns", patterns_i))
            explicit_i = explicit_ids[i]
            if explicit_i is not None:
                extras.append(("id", explicit_i))
            per_row_extra.append(extras)

        # Reuse one SQL template for the per-row INSERTs. Optional columns
        # omitted by a row receive NULL; a NULL integer primary key lets
        # SQLite assign that row's id automatically.
        all_columns: list[str] = list(base_columns)
        seen: set[str] = set(base_columns)
        for extras in per_row_extra:
            for col, _ in extras:
                if col not in seen:
                    seen.add(col)
                    all_columns.append(col)
        placeholders = ", ".join("?" for _ in all_columns)
        sql = f"INSERT INTO memories({', '.join(all_columns)}) VALUES ({placeholders})"

        # An explicit id with NULL for unspecified fields is fine because
        # we built the row parameter set to match the column list. Cells
        # where a column was never set get NULL.
        rows = []
        for i in range(len(items)):
            row: list[object] = [
                kinds[i], contents[i], metadatas[i], created_mses[i],
                access_counts[i], tenants[i],
            ]
            row_dict = dict(zip(all_columns, row))
            for col, val in per_row_extra[i]:
                row_dict[col] = val
            rows.append([row_dict.get(col) for col in all_columns])

        try:
            # AUDIT-I07: capture each assigned id, including interleaved
            # explicit ids, without another read or transaction boundary.
            new_ids: list[int] = []
            for row in rows:
                cur = self.conn.execute(sql, row)
                if cur.lastrowid is None:
                    raise StoreError("insert did not report an assigned id",
                                     E_INTERNAL)
                new_ids.append(int(cur.lastrowid))

            # Inline prepared links in the same transaction.
            for src, item_links in zip(new_ids, prepared_links):
                for dst, label in item_links:
                    self.conn.execute(
                        "INSERT OR IGNORE INTO edges(src, dst, label, created_ms) "
                        "VALUES (?, ?, ?, ?)",
                        (src, dst, label, now_ms),
                    )
            # ADR-08 / W3-3: FTS sync is in-transaction, exactly as the removed
            # triggers did. A crash between this and the commit cannot leave FTS
            # and rows divergent, because they commit together.
            #
            # Grouped by tenant because a batch may interleave them, and each
            # group goes to that tenant's own table. Resolving the table per
            # row would re-check the marker N times; grouping does it once per
            # distinct tenant and keeps the statement count proportional to
            # tenants rather than rows.
            by_tenant: dict[str, list[tuple[int, str]]] = {}
            for mid, content, tenant in zip(new_ids, contents, tenants):
                by_tenant.setdefault(tenant, []).append((int(mid), content))
            for tenant, postings in by_tenant.items():
                table = self._fts_table(tenant)
                self.conn.executemany(
                    f"INSERT INTO {table}(rowid, content) VALUES (?, ?)", postings
                )
            self.conn.commit()
        except sqlite3.Error as exc:
            # A failed batch must not leave partial rows behind: the next
            # unrelated commit would otherwise persist them with no vectors
            # in the index (BUG-03).
            raise _commit_or_rollback(self.conn, exc) from exc
        # ADR-08 / W3-3: the index is per-tenant, so a batch that interleaves
        # tenants must be split across sidecars. Grouped rather than resolved
        # per row so the statement count tracks tenants, not rows.
        def _add_to_index() -> None:
            by_tenant: dict[str, tuple[list[int], list]] = {}
            for mid, vec, tenant in zip(new_ids, vectors, tenants):
                ids, vecs = by_tenant.setdefault(tenant, ([], []))
                ids.append(int(mid))
                vecs.append(vec)
            for tenant, (ids, vecs) in by_tenant.items():
                self.index.add(ids, vecs, tenant)

        self._after_commit(_add_to_index, len(new_ids))
        return [
            _with_took({"id": mid, "kind": k}, t0)
            for mid, k in zip(new_ids, kinds)
        ]

    @_serialized
    def update_memory(self, memory_id: int, content: str | None = None,
                      metadata: dict | None = None,
                      tenant: str = "default") -> dict:
        t0 = time.perf_counter()
        memory_id = _require_int_id(memory_id, "memory id")
        row = self.get(memory_id, tenant)
        if row is None or row["deleted_ms"] is not None:
            raise StoreError(f"memory {memory_id} does not exist or is deleted", E_NOT_FOUND)
        updated: list[str] = []
        new_content = None
        if content is not None and content != row["content"]:
            new_content = content
            updated.append("content")
        new_metadata_json = None
        if metadata is not None:
            if not isinstance(metadata, dict):
                raise StoreError("metadata must be an object", E_TYPE)
            merged = json.loads(row["metadata"])
            merged.update(metadata)
            try:
                new_metadata_json = json.dumps(merged)
            except TypeError as exc:
                raise StoreError(
                    f"metadata must be JSON-serializable: {exc}", E_TYPE
                ) from exc
            updated.append("metadata")
        if not updated:
            return _with_took({"id": memory_id, "updated": []}, t0)
        if new_content is not None:
            # AUDIT-I21: the creation-time content policy also guards updates,
            # so the configured size bound is one contract across write paths.
            try:
                validate_content(new_content, self.cfg.max_content_chars)
            except TypeError as exc:
                raise StoreError(str(exc), E_TYPE) from exc
            except ValueError as exc:
                raise StoreError(str(exc), E_CONSTRAINT) from exc
            # AUDIT-I01: encode BEFORE any SQL mutation — an encoder failure
            # leaves content, metadata and vectors exactly as they were.
            vec = self.embedder.encode([new_content])[0]
        sets: list[str] = []
        params: list[str | int] = []
        if new_content is not None:
            sets.append("content = ?")
            params.append(new_content)
        if new_metadata_json is not None:
            sets.append("metadata = ?")
            params.append(new_metadata_json)
        params.append(memory_id)
        # ADR-08: the tenant check is a hard equality, not just a pre-check via
        # get() — a foreign row cannot be edited even if the id is guessed.
        params.append(tenant)
        try:
            self.conn.execute(
                f"UPDATE memories SET {', '.join(sets)} "
                f"WHERE id = ? AND tenant_id = ?", params
            )
            if new_content is not None:
                # AUDIT-I01: record the content revision in the SAME
                # transaction as the row update. A crash before the sidecar
                # persist re-embeds this id on the next open, so a committed
                # revision can never coexist with a stale vector.
                self.conn.execute(
                    "INSERT INTO meta(key, value) VALUES ('pending_reembed', ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (json.dumps(sorted(self._pending_reembed | {int(memory_id)})),),
                )
                # ADR-08 / W3-3: replace the FTS posting in the same
                # transaction, matching what the removed `memories_au` trigger
                # did (delete old content, insert new). Both halves target the
                # row's own tenant table, resolved from the row that was just
                # updated — not from the caller's argument, so the posting can
                # never land in a table other than the row's owner.
                table = self._fts_table(tenant)
                self.conn.execute(
                    f"DELETE FROM {table} WHERE rowid = ?", (int(memory_id),)
                )
                self.conn.execute(
                    f"INSERT INTO {table}(rowid, content) VALUES (?, ?)",
                    (int(memory_id), new_content),
                )
            self.conn.commit()
        except sqlite3.Error as exc:
            raise _commit_or_rollback(self.conn, exc) from exc
        if new_content is not None:
            self._pending_reembed.add(int(memory_id))
            self._after_commit(lambda: self.index.update(memory_id, vec, tenant), 1)
        return _with_took({"id": memory_id, "updated": updated}, t0)

    @_serialized
    def forget_many(self, memory_ids: list[int],
                    tenant: str = "default") -> dict:
        t0 = time.perf_counter()
        wanted = [_require_int_id(m, "memory id") for m in dict.fromkeys(memory_ids)]
        if not wanted:
            return _with_took({"forgotten": [], "missing": []}, t0)
        # BUG-A1-08: batch both statements. A caller passing more ids than the
        # connection's variable limit previously raised outright; a home with
        # more tombstoned rows than the limit could not be purged at all.
        batch = self._id_batch()
        forgotten: list[int] = []
        for part in _id_chunks(wanted, batch):
            placeholders = ",".join("?" * len(part))
            # ADR-08: id-addressed mutation is tenant-scoped — a caller cannot
            # tombstone another tenant's rows, no matter how many ids it names.
            live_rows = self.conn.execute(
                f"SELECT id FROM memories WHERE id IN ({placeholders}) "
                f"AND {_SELECTIVE} AND tenant_id = ?",
                [*part, tenant],
            ).fetchall()
            forgotten.extend(int(r["id"]) for r in live_rows)
        # AUDIT-I19: build the membership set once, not per wanted id.
        forgotten_set = set(forgotten)
        missing = [m for m in wanted if m not in forgotten_set]
        if not forgotten:
            return _with_took({"forgotten": [], "missing": missing}, t0)
        stamp = int(self.now_fn() * 1000)
        try:
            for part in _id_chunks(forgotten, batch):
                ph = ",".join("?" * len(part))
                self.conn.execute(
                    f"UPDATE memories SET deleted_ms = ? "
                    f"WHERE id IN ({ph}) AND {_SELECTIVE}",
                    [stamp, *part],
                )
            self.conn.commit()
        except sqlite3.Error as exc:
            raise _commit_or_rollback(self.conn, exc) from exc
        self._after_commit(lambda: self.index.remove(forgotten, tenant), len(forgotten),
                           compaction=True)
        return _with_took({"forgotten": forgotten, "missing": missing}, t0)

    @_serialized
    def link(self, src: int, dst: int, label: str = DEFAULT_LABEL,
             tenant: str = "default") -> None:
        src = _require_int_id(src, "link endpoint")
        dst = _require_int_id(dst, "link endpoint")
        # ADR-08: links only bind rows within one tenant, so a forged edge can
        # never bridge two tenants (the door `related()` would otherwise open).
        for mid in (src, dst):
            target = self.get(mid, tenant)
            if target is None or target["deleted_ms"] is not None:
                raise StoreError(
                    f"memory {mid} does not exist or is deleted", E_CONSTRAINT
                )
        try:
            self.conn.execute(
                "INSERT OR IGNORE INTO edges(src, dst, label, created_ms) VALUES (?, ?, ?, ?)",
                (src, dst, label, int(self.now_fn() * 1000)),
            )
            self.conn.commit()
        except sqlite3.Error as exc:
            raise _commit_or_rollback(self.conn, exc) from exc

    @_serialized
    def forget(self, memory_id: int, tenant: str = "default") -> dict:
        t0 = time.perf_counter()
        result = self.forget_many([memory_id], tenant)
        if not result["forgotten"]:
            raise StoreError(
                f"memory {memory_id} not found or already deleted", E_NOT_FOUND
            )
        return _with_took({"forgotten": memory_id}, t0)

    @_serialized
    def supersede(self, old_id: int, new_id: int,
                  tenant: str = "default") -> dict:
        old_id = _require_int_id(old_id, "supersede endpoint")
        new_id = _require_int_id(new_id, "supersede endpoint")
        if old_id == new_id:
            raise StoreError("supersede endpoints must differ", E_TYPE)
        # ADR-08: supersession, like linking, is within-tenant only.
        for mid in (old_id, new_id):
            row = self.get(mid, tenant)
            if row is None or row["deleted_ms"] is not None:
                raise StoreError(
                    f"memory {mid} does not exist or is deleted", E_NOT_FOUND
                )
            # BUG-09: superseding by an already-superseded row would close a
            # cycle (A->B then B->A) and drop both rows from the live set.
            if mid == new_id and row["superseded_by"] is not None:
                raise StoreError(f"memory {new_id} is already superseded", E_CONSTRAINT)
        try:
            cur = self.conn.execute(
                f"UPDATE memories SET superseded_by = ? "
                f"WHERE id = ? AND tenant_id = ? "
                f"AND superseded_by IS NULL AND {_SELECTIVE}",
                (new_id, old_id, tenant),
            )
            self.conn.commit()
        except sqlite3.Error as exc:
            raise _commit_or_rollback(self.conn, exc) from exc
        if cur.rowcount == 0:
            raise StoreError(f"memory {old_id} is already superseded", E_CONSTRAINT)
        # the old row leaves the live set, so treat it like a soft delete
        self._after_commit(lambda: self.index.remove([old_id], tenant), 1, compaction=True)
        return {"superseded": old_id, "by": new_id}

    def _validate_links(self, links: list[dict],
                        tenant: str = "default") -> list[tuple[int, str]]:
        prepared: list[tuple[int, str]] = []
        for link in links:
            if not isinstance(link, dict) or "to" not in link:
                raise StoreError(
                    "each link must be {'to': <existing memory id>, 'label': optional str}",
                    E_CONSTRAINT,
                )
            dst = _require_int_id(link["to"], "link target")
            # ADR-08: a link target must exist AND belong to the same tenant as
            # the row being written, so a batch can never forge a cross-tenant
            # edge through remember().
            target = self.get(dst, tenant)
            if target is None or target["deleted_ms"] is not None:
                raise StoreError(
                    f"link target {dst} does not exist or is deleted", E_CONSTRAINT
                )
            prepared.append((dst, str(link.get("label", "related"))))
        return prepared

    # -- reads -------------------------------------------------------------

    @_serialized
    def get(self, memory_id: int, tenant: str = "default") -> dict | None:
        memory_id = _require_int_id(memory_id, "memory id")
        # ADR-08: id-addressed reads are tenant-scoped, so a caller can never
        # read another tenant's row by guessing or enumerating ids.
        row = self.conn.execute(
            "SELECT * FROM memories WHERE id = ? AND tenant_id = ?",
            (memory_id, tenant),
        ).fetchone()
        return _row_to_dict(row) if row else None

    @_serialized
    def query(self, spec: dict | None = None, *,
              k: int = 5, tenant: str = "default", kind: str | None = None,
              agent_id: str | None = None, max_hops: int = 2,
              min_score: float | None = None,
              filter_metadata: dict | None = None,
              text: str | None = None, semantic: str | None = None,
              graph_from: int | None = None,
              as_of: int | None = None) -> list[dict]:
        """One ranked result from all four capabilities (the unified surface).

        Reaches the graph by *content* rather than id, and returns one ranked
        list rather than four result sets the agent must merge itself.

        Spec keys, matching what an agent will actually want to express:
          text / semantic   lexical + dense query text (aliases in v1)
          graph_from        a memory id to start traversing from, instead of
                            seeding from the fused text ranking
          kind / agent_id   relational filters (the existing vocabulary)
          filter_metadata   exact metadata equality; a scalar value
                            matches by membership against a list-valued
                            key (e.g. {"entities": "Ada Lovelace"})
          min_score         post-filter on the final score
          as_of             temporal fence (epoch ms): only rows with
                            created_ms <= as_of are visible, on every leg

        The tenant fence holds here exactly as on every other tool: `tenant` is
        an internal keyword set by the server from the auth context, and the
        spec must NOT carry a tenant key. A hallucinated `tenant` is rejected
        loudly -- the structural twin of the no-tenant-argument invariant that
        tenancy_tool_surface tests enforce on the MCP signatures.
        """
        if spec is None:
            spec = {}
        if not isinstance(spec, dict):
            raise StoreError("query spec must be a dict", E_TYPE)
        if "tenant" in spec or "tenant_id" in spec:
            raise StoreError(
                "query spec must not contain a tenant key; the tenant comes "
                "from the authenticated request, never from the query",
                E_TYPE)

        text = spec.get("text") or text
        semantic = spec.get("semantic") or semantic
        if text is not None and not isinstance(text, str):
            raise StoreError("query text must be a string", E_TYPE)
        if semantic is not None and not isinstance(semantic, str):
            raise StoreError("query text must be a string", E_TYPE)
        graph_from = spec.get("graph_from") if spec.get("graph_from") is not None else graph_from
        if graph_from is not None:
            graph_from = _require_int_id(graph_from, "graph_from")
        if spec.get("kind") is not None:
            kind = spec["kind"]
        if spec.get("agent_id") is not None:
            agent_id = spec["agent_id"]
        if spec.get("max_hops") is not None:
            max_hops = _require_int_param(spec["max_hops"], "max_hops")
        graph_spec = spec.get("graph")
        if isinstance(graph_spec, dict):
            max_hops = _require_int_param(
                graph_spec.get("hops", max_hops), "max_hops")
            # graph_from is the seed override when the caller knows the id
            # explicitly; {"graph": {"hops": N}} alone means "seed from text".
            if graph_from is None and graph_spec.get("from") is not None:
                graph_from = _require_int_id(graph_spec["from"], "graph_from")
        else:
            max_hops = _require_int_param(max_hops, "max_hops")
        if spec.get("min_score") is not None:
            min_score = _require_finite_score(spec["min_score"])
        elif min_score is not None:
            min_score = _require_finite_score(min_score)
        if spec.get("filter_metadata") is not None:
            filter_metadata = spec["filter_metadata"]
        if spec.get("as_of") is not None:
            as_of = _require_int_param(spec["as_of"], "as_of")
        elif as_of is not None:
            as_of = _require_int_param(as_of, "as_of")

        if not (text or semantic or graph_from):
            raise StoreError(
                "query spec must include at least one of text, semantic, or "
                "graph_from; an empty query would silently return an arbitrary "
                "result set", E_TYPE)

        from .recall import run_recall

        if text or semantic:
            # The hybrid path. One string in v1: if the caller gave only
            # `semantic`, route through recall with that text; otherwise `text`
            # drives the lexical leg. Splitting the two strings is a later
            # refinement -- forcing the distinction now would be a contract the
            # agent cannot actually distinguish from its own inputs.
            effective_query = str(text or semantic or "").strip()
            results = run_recall(self, effective_query, k, kind, None, agent_id,
                                 None, log_query=self._query_log_enabled,
                                 tenant=tenant, max_hops=max_hops, as_of=as_of,
                                 read_only=self._read_only)
            # Graph participation: run_recall already fused the graph leg when
            # graph_weight > 0. If the caller asked for graph reachability via
            # the spec, we additionally ANNOTATE which rows came via graph.
            # This is provenance, not result-surgery.
            self._annotate_sources(results, tenant=tenant)
        else:
            # Graph-only: no text to embed, so traverse from the known id.
            assert graph_from is not None, "guarded above: no text implies graph_from"
            results = self._graph_only_query(
                graph_from, k=k, kind=kind, agent_id=agent_id, tenant=tenant,
                max_hops=max_hops, as_of=as_of)
            self._annotate_sources(results, tenant=tenant, graph_only=True)

        if min_score is not None:
            results = [r for r in results
                       if r.get("score", float("-inf")) >= min_score]
        if filter_metadata:
            results = [
                r for r in results
                if all(self._metadata_matches(r.get("metadata"), k_, v)
                       for k_, v in filter_metadata.items())
            ]
        return results[:k] if len(results) > k else results

    def _annotate_sources(self, results: list[dict], *,
                          tenant: str = "default",
                          graph_only: bool = False) -> None:
        """Add `sources` to each row, naming the legs that could have found it.

        Provenance is a correctness feature: without it a graph-surfaced row is
        indistinguishable from a ranking bug. The annotation is additive and
        never affects ordering or filtering.
        """
        graph_ids: set[int] = set()
        if graph_only:
            graph_ids = {r["id"] for r in results}
        else:
            # Cheap reconstruction of which rows the text legs and the graph
            # leg each produced, from the same fenced data the recall used.
            # This deliberately does not re-run the query: it answers "which
            # legs contributed" with the data already in hand.
            try:
                graph_ids = set(self.graph_leg_last or ())
            except AttributeError:
                graph_ids = set()
        for r in results:
            sources = []
            if r["id"] in graph_ids:
                sources.append("graph")
            # A row that came back through recall necessarily passed the text
            # legs or the graph leg; be honest about what we know.
            if r["id"] not in graph_ids and r.get("score") is not None:
                sources.append("text")
            if not sources:
                sources.append("unknown")
            r["sources"] = sources

    def _metadata_matches(self, metadata, key: str, value) -> bool:
        """Exact equality on one metadata key, tolerant of non-object metadata.

        `metadata` is a JSON column that can legitimately hold a list, a string
        or a number (recall._as_mapping exists for exactly this reason). A key
        filter is only meaningful for object metadata; everything else does not
        match, and must not raise.

        List-valued keys (the auto-extracted `entities` list is the shipped
        example) match by membership: a scalar filter value matches when it is
        an element of the list, so `filter_metadata={"entities": "Ada
        Lovelace"}` finds every memory tagged with that entity. A list filter
        value keeps exact-equality semantics against the whole list. This only
        ever ADDS matches relative to pure equality -- previously a scalar
        filter could never match a list-valued key at all.
        """
        if not isinstance(metadata, dict):
            return False
        actual = metadata.get(key)
        if isinstance(actual, list) and not isinstance(value, list):
            return value in actual
        return actual == value

    def _graph_only_query(self, graph_from: int, *, k: int, kind: str | None,
                          agent_id: str | None, tenant: str,
                          max_hops: int, as_of: int | None = None) -> list[dict]:
        """Traverse from a known memory id with no text leg at all."""
        ranked = self.graph_ranking([int(graph_from)], kind=kind,
                                    agent_id=agent_id, tenant=tenant,
                                    depth=max_hops,
                                    budget=max(4 * k, 256), as_of=as_of)
        rows: list[dict] = []
        for mid in ranked[:k]:
            row = self.get(mid, tenant=tenant)
            if row is not None:
                row["score"] = 0.0   # no text evidence; score is not comparable
                rows.append(row)
        return rows

    @_serialized
    def recall(self, query: str, k: int = 5, kind: str | None = None,
               k_fetch: int | None = None, agent_id: str | None = None,
               reranker: str | None = None, tenant: str = "default",
               as_of: int | None = None) -> list[dict]:
        if not isinstance(query, str):
            raise StoreError("query text must be a string", E_TYPE)
        if isinstance(k, bool) or not isinstance(k, int):
            raise StoreError("k must be an integer >= 1", E_TYPE)
        if k_fetch is not None and k_fetch:
            _require_int_param(k_fetch, "k_fetch")
        if as_of is not None:
            as_of = _require_int_param(as_of, "as_of")
        from .recall import run_recall
        return run_recall(self, query, k, kind, k_fetch, agent_id, reranker,
                          log_query=self._query_log_enabled, tenant=tenant,
                          as_of=as_of, read_only=self._read_only)

    @_serialized
    def search(self, sql: str, tenant: str = "default", *,
               unscoped: bool = False) -> dict:
        # ADR-08: raw SQL cannot be tenant-scoped safely — SQLite's authorizer
        # sees column names, never predicate values, so a `WHERE` is invisible
        # to it and `SELECT * FROM memories` would cross tenants.
        #
        # The gate is the `unscoped` CAPABILITY, set only by a transport that
        # knows the whole home is one trust domain (the CLI, and stdio via
        # attach_tools). It used to be `tenant != "default"` — a comparison
        # against an operator-controlled *name*. `default` is a legal tenant id
        # in a key map, so a credential registered under the most natural name
        # (the same one every single-tenant deployment already uses) unlocked
        # an unscoped read of every tenant's rows. The name is data; the
        # capability is not, so the capability is what we branch on.
        if not unscoped:
            raise StoreError(
                "search is unavailable to scoped tenants; run it via the "
                "single-tenant CLI where the whole home is one trust domain",
                E_READ_ONLY,
            )
        if not isinstance(sql, str):
            raise StoreError("sql must be a string", E_TYPE)
        t0 = time.perf_counter()
        statement = " ".join(sql.split()).rstrip(";").strip()
        match = _SQL_FIRST_WORD.match(statement)
        first = (match.group(1).lower() if match else "")
        if first not in ("select", "with"):
            raise StoreError(
                "only read-only SELECT / WITH statements are allowed", E_READ_ONLY
            )

        # The allowlist alone cannot stop SQLite's data-modifying CTEs
        # ("WITH t AS (...) DELETE FROM ..."); the authorizer is enforcement.
        def _readonly(action, arg1, arg2, dbname, source):
            if action in (
                sqlite3.SQLITE_SELECT,
                sqlite3.SQLITE_READ,
                sqlite3.SQLITE_FUNCTION,
                sqlite3.SQLITE_RECURSIVE,
            ):
                return sqlite3.SQLITE_OK
            # FTS5 internals read PRAGMA data_version; that single pragma is
            # safe — every other one stays denied
            if action == sqlite3.SQLITE_PRAGMA and arg1 == "data_version":
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        # AUDIT-I05: the progress handler fires once per N SQLite VM
        # instructions, so the callback count must be budget / N — counting
        # callbacks against the instruction budget under-counted ~10,000x.
        # A monotonic deadline bounds wall-clock work, and a byte cap bounds
        # the materialized result. A VM-callback deadline cannot interrupt a
        # long-running scalar function mid-call; hard wall-clock guarantees
        # would need process isolation, which this local channel does not do.
        interval = 1_000
        max_callbacks = max(1, self.max_query_steps // interval)
        deadline = time.monotonic() + _QUERY_WALL_CLOCK_LIMIT_S
        state = {"steps": 0}

        def _progress():
            state["steps"] += 1
            if state["steps"] > max_callbacks or time.monotonic() > deadline:
                return 1
            return 0

        self.conn.set_authorizer(_readonly)
        self.conn.set_progress_handler(_progress, interval)
        rows: list = []
        bytes_seen = 0
        over_bytes = False
        try:
            cursor = self.conn.execute(statement)
            columns = [d[0] for d in cursor.description] if cursor.description else []
            while True:
                batch = cursor.fetchmany(256)
                if not batch:
                    break
                for row in batch:
                    bytes_seen += sum(len(c) if isinstance(c, str) else 8
                                      for c in row)
                    rows.append(row)
                    if bytes_seen > _QUERY_RESULT_BYTES_LIMIT:
                        over_bytes = True
                        break
                if over_bytes or len(rows) > self.cfg.max_search_rows:
                    break
        except sqlite3.DatabaseError as exc:
            raise StoreError(*_classify_sqlite_error(exc)) from exc
        finally:
            self.conn.set_authorizer(None)
            self.conn.set_progress_handler(None, 0)
        truncated = over_bytes or len(rows) > self.cfg.max_search_rows
        result = _with_took({
            "columns": columns,
            "rows": [list(r) for r in rows[: self.cfg.max_search_rows]],
            "truncated": truncated,
        }, t0)
        _record_query(self, "search", sql, len(rows), result["took_ms"], None,
                       tenant=tenant)
        return result

    @_serialized
    def related(self, memory_id: int, max_hops: int = 2,
                label: str | None = None,
                tenant: str = "default",
                as_of: int | None = None) -> list[dict]:
        memory_id = _require_int_id(memory_id, "memory id")
        max_hops = _require_int_param(max_hops, "max_hops")
        if as_of is not None:
            as_of = _require_int_param(as_of, "as_of")
        # client-supplied hops are clamped: undirected recursion without visit
        # tracking is exponential even with modest depth
        hops = max(1, min(max_hops, 8))
        join_cond = "(e.src = walk.node OR e.dst = walk.node)"
        # placeholder order: start node, seen-init, [label], depth limit,
        # tenant (fence), as_of (temporal fence), exclude-start,
        # tenant (final), as_of (final)
        params: list = [memory_id, memory_id]
        if label is not None:
            join_cond += " AND e.label = ?"
            params.append(label)
        params.extend([hops, tenant, as_of, as_of])
        rows = self.conn.execute(
            f"""
            WITH RECURSIVE walk(node, depth, seen) AS (
                SELECT ?, 0, ',' || CAST(? AS TEXT) || ','
                UNION ALL
                SELECT n.id,
                       walk.depth + 1,
                       walk.seen || CAST(n.id AS TEXT) || ','
                FROM walk
                JOIN edges e ON {join_cond}
                JOIN memories n
                  ON n.id = CASE WHEN e.src = walk.node THEN e.dst ELSE e.src END
                WHERE walk.depth < ?
                  -- ADR-08: the walk never leaves the requesting tenant — a
                  -- forged cross-tenant edge is refused at link() time, and
                  -- even a historical one stops here because the neighbour is
                  -- only followed when it belongs to this tenant.
                  AND n.tenant_id = ?
                  -- temporal fence: `as_of` hides rows created after it,
                  -- so the walk cannot traverse *through* a future row
                  -- either (a post-filter would still leak its subtree).
                  AND (? IS NULL OR n.created_ms <= ?)
                  AND instr(walk.seen, ',' || CAST(n.id AS TEXT) || ',') = 0
            )
            SELECT m.id, m.kind, m.content, MIN(walk.depth) AS depth
            FROM walk JOIN memories m ON m.id = walk.node
            WHERE m.deleted_ms IS NULL AND m.superseded_by IS NULL AND m.id != ?
              AND m.tenant_id = ?
              AND (? IS NULL OR m.created_ms <= ?)
            GROUP BY m.id, m.kind, m.content
            ORDER BY depth, m.id
            LIMIT 200
            """,
            [*params, memory_id, tenant, as_of, as_of],
        ).fetchall()
        return [_row_to_dict(r) for r in rows]

    # -- maintenance -------------------------------------------------------

    @_serialized
    def check(self) -> dict:
        # ADR-08 / W3-3: one integrity check per tenant table. A single check
        # against one shared table no longer covers the corpus, and a broken
        # tenant's index must be named rather than summarised away — so the
        # first failure is reported with the tenant it belongs to.
        fts_integrity = "ok"
        try:
            from .tenant_schema import list_registered

            for tenant in list_registered(self.conn):
                table = self._fts_table(tenant)
                self.conn.execute(
                    f"INSERT INTO {table}({table}) VALUES('integrity-check')"
                )
            self.conn.commit()
        except sqlite3.DatabaseError as exc:
            self.conn.rollback()
            fts_integrity = str(exc)
        live = int(self.conn.execute(
            f"SELECT COUNT(*) FROM memories WHERE {_SELECTIVE}"
        ).fetchone()[0])
        orphan_edges = int(self.conn.execute(
            "SELECT COUNT(*) FROM edges e WHERE NOT EXISTS "
            "(SELECT 1 FROM memories m WHERE m.id = e.src) OR NOT EXISTS "
            "(SELECT 1 FROM memories m WHERE m.id = e.dst)"
        ).fetchone()[0])
        wal_path = self._home() / "omnidb.db-wal"
        return {
            "fts_integrity": fts_integrity,
            "index_drift": abs(self.index.active_count() - live),
            "orphan_edges": orphan_edges,
            "wal_bytes": wal_path.stat().st_size if wal_path.exists() else 0,
            "soft_deleted": int(self.conn.execute(
                "SELECT COUNT(*) FROM memories WHERE deleted_ms IS NOT NULL"
            ).fetchone()[0]),
            "superseded": int(self.conn.execute(
                "SELECT COUNT(*) FROM memories WHERE superseded_by IS NOT NULL"
            ).fetchone()[0]),
        }

    @_serialized
    def purge(self, do_vacuum: bool = False,
              tenant: str = "default") -> dict:
        # DEBT-01: superseded-only rows were never purgeable and appeared in
        # no report. Capture the id set first, null their superseded_by
        # references (the FK has no cascade and purgees may reference each
        # other), then hard-delete by id.
        try:
            # ADR-08: purge is tenant-scoped — a caller can only reclaim space
            # for its own soft-deleted rows, never another tenant's.
            ids = [int(r[0]) for r in self.conn.execute(
                "SELECT id FROM memories "
                "WHERE (deleted_ms IS NOT NULL OR superseded_by IS NOT NULL) "
                "AND tenant_id = ?",
                (tenant,),
            ).fetchall()]
            purged = 0
            # BUG-A1-08: both statements batch. A home holding more purgeable
            # rows than the connection's variable limit could not be purged at
            # all — the placeholder list was built unbounded, so the statement
            # raised and the operator had no way to reclaim the space.
            batch = self._id_batch()
            # ADR-08 / W3-3: purge is already tenant-scoped, so every id in
            # `ids` belongs to the one tenant and one table resolves for the
            # whole batch — no per-chunk lookup.
            fts = self._fts_table(tenant)
            for part in _id_chunks(ids, batch):
                ph = ",".join("?" * len(part))
                self.conn.execute(
                    f"UPDATE memories SET superseded_by = NULL WHERE id IN ({ph})",
                    part,
                )
                # ADR-08 / W3-3: drop the FTS postings in the same transaction,
                # matching what the removed `memories_ad` trigger did.
                self.conn.execute(
                    f"DELETE FROM {fts} WHERE rowid IN ({ph})", part
                )
                cur = self.conn.execute(
                    f"DELETE FROM memories WHERE id IN ({ph})", part
                )
                purged += max(int(cur.rowcount), 0)
            if not ids:
                cur = self.conn.execute("SELECT 1 WHERE 0")
            self.conn.commit()
        except sqlite3.Error as exc:
            raise _commit_or_rollback(self.conn, exc) from exc
        if do_vacuum:
            self.conn.execute("VACUUM")
            self.conn.commit()
        # Rows are gone; their vectors are not. `forget` marked each id dead in
        # the index, so `active_count()` reads correctly — which is exactly why
        # this looked fine — but the raw float data for an erased memory stays
        # in the sidecar, and the tombstones that tracked it stay forever, since
        # compaction only reclaims ids above dead_compact_ratio and a purge can
        # drive that ratio to zero by removing the rows those tombstones
        # pointed at (audit R7).
        #
        # A full rebuild from live rows is the mechanism that actually drops
        # them, so purge does it directly rather than waiting for a ratio that
        # may never be reached. Brute needs nothing: its .npz is rewritten from
        # live rows on every flush.
        rebuilt: dict | None = None
        if purged and self.index.configured_kind == "hnsw":
            rebuilt = self.rebuild_index(reason="purge", tenant=tenant)
        result: dict = {"purged": purged}
        if rebuilt is not None:
            result["index"] = {"rebuilt": rebuilt["rebuilt"],
                               "kind": rebuilt["index_kind"]}
        return result

    def _schedule_compaction_if_needed(self) -> None:
        if (self.index.configured_kind == "hnsw"
                and self.index.dead_ratio >= self.cfg.dead_compact_ratio):
            set_meta(self.conn, "compaction_due", "1")

    @_serialized
    def rebuild_index(self, reason: str = "manual",
                      tenant: str | None = None) -> dict:
        """Full vector rebuild from DB contents (compaction / sidecar loss).

        ADR-08 / W3-3: per tenant. With one sidecar per tenant, a rebuild is
        "drop this tenant's index and rebuild it from its own rows" — and it
        *must* be per tenant, because rebuilding one tenant's index from the
        whole home's rows would index another tenant's memories into it.

        `tenant=None` rebuilds every tenant that owns rows, which is what
        compaction and the purge-after-delete path want.
        """
        from .vector_index import BruteForceIndex, HnswlibIndex

        self._mark_dirty()
        targets = ([tenant] if tenant is not None
                   else self._tenants_with_rows())
        home = self._home()
        dim = self.embedder.dim
        rebuilt = 0

        for one in targets:
            rows = self.conn.execute(
                f"SELECT id, content FROM memories WHERE {_SELECTIVE} "
                f"AND tenant_id = ? ORDER BY id", (one,)
            ).fetchall()
            is_hnsw = self.index.configured_kind == "hnsw"

            # BUG-A1-12: construct first, unlink after. The old order deleted
            # the sidecar and then constructed its replacement, so a constructor
            # failure (dim mismatch, hnswlib error) destroyed the only vector
            # copy and forced a full re-embed. Building into a scratch path and
            # publishing with os.replace makes a failed rebuild a no-op.
            canonical = (home / index_name(one, "hnsw") if is_hnsw
                         else home / index_name(one, "npz"))
            scratch_path = canonical.with_name(canonical.name + ".rebuilding")
            scratch_path.unlink(missing_ok=True)
            (scratch_path.with_name(scratch_path.name + ".deleted.json")
             ).unlink(missing_ok=True)

            fresh: HnswlibIndex | BruteForceIndex
            if is_hnsw:
                fresh = HnswlibIndex(scratch_path, dim, count_hint=len(rows),
                                     ef_search=self.cfg.ef_search)
            else:
                fresh = BruteForceIndex(scratch_path, dim)

            chunk = 512
            for start in range(0, len(rows), chunk):
                part = rows[start:start + chunk]
                vectors = self.embedder.encode([r["content"] for r in part])
                fresh.add([int(r["id"]) for r in part], vectors)
            # Materialise the scratch artifacts BEFORE publishing. An index
            # object writes nothing to disk until persist(), so replacing first
            # would rename a file that does not exist yet.
            fresh.persist()
            scratch_deleted = scratch_path.with_name(
                scratch_path.name + ".deleted.json")
            os.replace(scratch_path, canonical)
            if scratch_deleted.exists():
                os.replace(scratch_deleted, canonical.with_name(
                    canonical.name + ".deleted.json"))
            # The index object keeps writing to self.path, so repoint it at the
            # published name before it becomes the live backend. The tombstone
            # sidecar must be repointed under its REAL attribute name: guarded
            # by `hasattr(fresh, "deleted_path")` (no such attribute) the
            # repoint was silently skipped, so every later persist() wrote
            # tombstones to the scratch file while the canonical sidecar stayed
            # empty — and the open path, which reads only the canonical name,
            # resurrected every deleted row into dense results after a reopen.
            fresh.path = canonical
            if hasattr(fresh, "_deleted_path"):
                fresh._deleted_path = canonical.with_name(
                    canonical.name + ".deleted.json")
            self.index.replace_backend(one, fresh)
            rebuilt += len(rows)

        self._persist_index()
        set_meta(self.conn, "compaction_due", "0")
        set_meta(self.conn, "last_rebuild_reason", reason)
        return {"rebuilt": rebuilt, "reason": reason,
                "index_kind": self.index.configured_kind,
                "tenants": targets}

    # -- introspection -----------------------------------------------------

    @_serialized
    def stats(self, tenant: str = "default") -> dict:
        """Tenant-scoped database statistics.

        Every count in this payload is fenced by `tenant`. `edges` is counted
        through its source memory because the table has no `tenant_id` column,
        and `files` lists only the database artefacts rather than the whole home
        (audit C7) — a home-wide listing disclosed `tenants.json` and per-file
        sizes, which vary with other tenants' activity.
        """
        t0 = time.perf_counter()
        # ADR-08: every tenant-scoped count is fenced — the audit's MT-02
        # bypass exposed `agents` (and, by the same shape, `live`/`by_kind`) to
        # any caller, so these now take an explicit tenant.
        kinds = {
            r["kind"]: r["n"]
            for r in self.conn.execute(
                f"SELECT kind, COUNT(*) AS n FROM memories "
                f"WHERE {_SELECTIVE} AND tenant_id = ? GROUP BY kind",
                (tenant,),
            )
        }
        deleted = self.conn.execute(
            "SELECT COUNT(*) FROM memories WHERE deleted_ms IS NOT NULL "
            "AND tenant_id = ?", (tenant,)
        ).fetchone()[0]
        total = self.conn.execute(
            "SELECT COUNT(*) FROM memories WHERE tenant_id = ?", (tenant,)
        ).fetchone()[0]
        superseded = self.conn.execute(
            "SELECT COUNT(*) FROM memories WHERE superseded_by IS NOT NULL "
            "AND tenant_id = ?", (tenant,)
        ).fetchone()[0]
        # Dashboard-free ops summary (loop tick 11): the numbers an operator
        # needs to decide whether to consolidate, compact, or investigate,
        # without opening SQLite. Every field is tenant-fenced by the same
        # predicate as `live`, and every statement is a fixed literal (SEC-A3-10).
        # `entities` is a JSON-array membership probe over metadata, not a
        # substring search: json_each yields one row per array element, so
        # rows whose metadata holds a non-array (or no entities) simply do
        # not match.
        activity_row = self.conn.execute(
            f"SELECT COUNT(*) AS total, "
            f"SUM(CASE WHEN {_SELECTIVE} THEN 1 ELSE 0 END) AS live, "
            "SUM(CASE WHEN deleted_ms IS NOT NULL THEN 1 ELSE 0 END) AS deleted, "
            "SUM(CASE WHEN superseded_by IS NOT NULL THEN 1 ELSE 0 END) "
            "AS superseded, "
            "MIN(created_ms) AS oldest_created_ms, "
            "MAX(created_ms) AS newest_created_ms, "
            "SUM(CASE WHEN kind = 'episodic' "
            "AND deleted_ms IS NULL AND superseded_by IS NULL "
            "AND json_extract(metadata, '$.consolidated') IS NULL "
            "THEN 1 ELSE 0 END) AS unconsolidated_episodes, "
            "SUM(access_count) AS total_accesses, "
            "MAX(access_count) AS most_accessed_count "
            "FROM memories WHERE tenant_id = ?",
            (tenant,),
        ).fetchone()
        entities_tagged = self.conn.execute(
            "SELECT COUNT(DISTINCT m.id) FROM memories m "
            "JOIN json_each(m.metadata, '$.entities') je "
            "WHERE m.tenant_id = ? "
            "AND m.deleted_ms IS NULL AND m.superseded_by IS NULL",
            (tenant,),
        ).fetchone()[0]
        activity = {
            "total_rows": int(activity_row["total"] or 0),
            "superseded": int(activity_row["superseded"] or 0),
            "oldest_created_ms": activity_row["oldest_created_ms"],
            "newest_created_ms": activity_row["newest_created_ms"],
            "unconsolidated_episodes":
                int(activity_row["unconsolidated_episodes"] or 0),
            "entities_tagged_rows": int(entities_tagged),
            "total_accesses": int(activity_row["total_accesses"] or 0),
            "most_accessed_count":
                int(activity_row["most_accessed_count"] or 0),
        }
        agents = {
            r["agent_id"]: r["n"]
            for r in self.conn.execute(
                f"SELECT agent_id, COUNT(*) AS n FROM memories "
                f"WHERE agent_id IS NOT NULL AND {_SELECTIVE} "
                f"AND tenant_id = ? "
                f"GROUP BY agent_id ORDER BY n DESC, agent_id LIMIT 20",
                (tenant,),
            )
        }
        # `edges` has no tenant_id column (db.py:_MIGRATION_1) — migration 4 adds
        # one to memories and queries only. Counting it directly therefore
        # returned the whole home's total to every tenant, which is why this
        # counts through the src memory instead of assuming a fence that the
        # schema cannot express (audit C7).
        edges = self.conn.execute(
            "SELECT COUNT(*) FROM edges e "
            "JOIN memories m ON m.id = e.src "
            "WHERE m.tenant_id = ?",
            (tenant,),
        ).fetchone()[0]
        # A home-wide listing disclosed tenants.json, the lock file and per-file
        # sizes — all of which vary with another tenant's activity (audit C7).
        # Scoped tenants get only the database artefacts, which are deployment
        # facts; the single-tenant caller owns the whole home, so it still gets
        # the sidecars an operator needs for disk accounting (I-05).
        if tenant == DEFAULT_TENANT:
            files = {
                p.name: p.stat().st_size
                for p in sorted(self._home().iterdir())
                if p.is_file()
            }
        else:
            files = {
                p.name: p.stat().st_size
                for p in sorted(self._home().iterdir())
                if p.is_file() and p.name.startswith("omnidb.db")
            }
        index_count = self.index.active_count()
        # An index holding fewer vectors than there are live rows is the
        # divergence that matters: dense recall will miss rows silently. Stated
        # in the payload, not just on stderr, because an MCP caller reading
        # `stats` cannot see the opener's stderr (audit C6).
        index_drift = self.index_degraded_reason or (
            f"index holds {index_count} vectors for {sum(kinds.values())} live rows"
            if index_count != sum(kinds.values()) else None
        )
        payload = {
            "tenant": tenant,
            "live": sum(kinds.values()),
            "total_rows": int(total),
            "by_kind": kinds,
            "soft_deleted": deleted,
            "superseded": int(superseded),
            "activity": activity,
            "agents": agents,
            "edges": edges,
            "embedder": {"name": self.embedder.name, "dim": self.embedder.dim},
            "index": {
                "kind": self.index.kind,
                "count": index_count,
                "dead_ratio": round(getattr(self.index, "dead_ratio", 0.0), 4),
            },
            "index_drift": index_drift,
            "pending_compaction": get_meta(self.conn, "compaction_due") == "1",
            "reconciled_at": get_meta(self.conn, "reconciled_at"),
            "wal_bytes": files.get("omnidb.db-wal", 0),
            "files": files,
            "cold_start_ms": self._cold_start_ms,
            "took_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        return payload

    @_serialized
    def briefing(self, *, tenant: str = "default", agent_id: str | None = None,
                 limit: int = 10, kind: str | None = None) -> dict:
        """Session briefing: what an agent waking up cold should know first.

        One tenant-fenced read returning (a) the most recent live memories
        overall, (b) the most recent per kind (`episodic` / `semantic` /
        `procedural`) so the briefing is never dominated by one kind, and
        (c) the most frequently accessed live memories -- the working set.
        This is memory-graph's `briefing` primitive, shaped for OmniDB's
        schema: counts come from `stats`' fencing pattern (`_SELECTIVE` +
        `tenant_id = ?`), rows are full memory dicts via `get`, and every
        section is tenant-scoped (an optional `agent_id` narrows further).
        `limit` bounds each section (clamped 1..50).
        """
        limit = max(1, min(_require_int_param(limit, "limit"), 50))
        # Fixed-shape statements only (SEC-A3-10): the agent/kind filters are
        # written out as literals, never spliced from a parameter. Each query
        # is a tenant-fenced, live-rows SELECT with a constant ORDER BY.
        def recent_ids(n: int) -> list[int]:
            rows = self.conn.execute(
                f"SELECT id FROM memories WHERE {_SELECTIVE} AND tenant_id = ? "
                "AND (? IS NULL OR agent_id = ?) "
                "ORDER BY created_ms DESC, id DESC LIMIT ?",
                (tenant, agent_id, agent_id, n),
            ).fetchall()
            return [int(r[0]) for r in rows]

        def recent_ids_by_kind(k: str, n: int) -> list[int]:
            rows = self.conn.execute(
                f"SELECT id FROM memories WHERE {_SELECTIVE} AND tenant_id = ? "
                "AND (? IS NULL OR agent_id = ?) AND kind = ? "
                "ORDER BY created_ms DESC, id DESC LIMIT ?",
                (tenant, agent_id, agent_id, k, n),
            ).fetchall()
            return [int(r[0]) for r in rows]

        def frequent_ids(n: int) -> list[int]:
            rows = self.conn.execute(
                f"SELECT id FROM memories WHERE {_SELECTIVE} AND tenant_id = ? "
                "AND (? IS NULL OR agent_id = ?) "
                "ORDER BY access_count DESC, id DESC LIMIT ?",
                (tenant, agent_id, agent_id, n),
            ).fetchall()
            return [int(r[0]) for r in rows]

        recent = recent_ids(limit)
        by_kind: dict[str, list[int]] = {}
        for k in ("episodic", "semantic", "procedural"):
            if kind is not None and k != kind:
                by_kind[k] = []
                continue
            by_kind[k] = recent_ids_by_kind(k, max(1, limit // 2))
        frequent = frequent_ids(limit)

        def materialise(ids: list[int]) -> list[dict]:
            out = []
            for mid in ids:
                row = self.get(mid, tenant=tenant)
                if row is not None:
                    out.append(row)
            return out

        return {
            "tenant": tenant,
            "agent_id": agent_id,
            "recent": materialise(recent),
            "by_kind": {k: materialise(v) for k, v in by_kind.items()},
            "most_accessed": materialise(frequent),
        }

    @_serialized
    def tenants(self) -> list[dict]:
        """Every tenant that owns at least one row in this home, with live and
        soft-deleted counts and a per-kind breakdown (ADR-08 observability).

        This is the single-tenant-operator view — the CLI and a deployment owner
        inspecting a home before they wire `serve-http`. It is deliberately NOT
        exposed as an MCP tool: an authenticated tenant may only see its own rows
        through `stats(tenant)`, never the roster of other tenants. It is pure
        read-only SQL, so it takes no write lock and persists nothing.
        """
        rows = self.conn.execute(
            "SELECT tenant_id, "
            f"SUM(CASE WHEN {_SELECTIVE} THEN 1 ELSE 0 END) AS live, "
            "SUM(CASE WHEN deleted_ms IS NOT NULL THEN 1 ELSE 0 END) AS soft_deleted, "
            "SUM(CASE WHEN deleted_ms IS NULL AND superseded_by IS NOT NULL "
            "THEN 1 ELSE 0 END) AS superseded, "
            "COUNT(*) AS total "
            "FROM memories GROUP BY tenant_id ORDER BY live DESC, tenant_id"
        ).fetchall()
        by_kind: dict[str, dict] = {}
        for r in self.conn.execute(
            f"SELECT tenant_id, kind, COUNT(*) AS n FROM memories "
            f"WHERE {_SELECTIVE} GROUP BY tenant_id, kind"
        ):
            by_kind.setdefault(r["tenant_id"], {})[r["kind"]] = int(r["n"])
        return [
            {
                "tenant": r["tenant_id"],
                "live": int(r["live"]),
                "soft_deleted": int(r["soft_deleted"]),
                "superseded": int(r["superseded"]),
                "total": int(r["total"]),
                "by_kind": by_kind.get(r["tenant_id"], {}),
            }
            for r in rows
        ]

    @_serialized
    def query_stats(self, hours: float = 24.0,
                    tenant: str | None = None) -> dict:
        """Aggregate the query log over a trailing window (F-02).

        Read-only; an empty queries table (log disabled) yields empty
        structures rather than an error.

        `tenant` scopes the aggregation to one tenant's own queries. It is
        optional and defaults to the whole home because the single-tenant
        operator's view is the unscoped one; on a multi-tenant home the caller
        passes a tenant to avoid one tenant seeing another's query text.
        """
        window = max(_require_finite_score(hours, "hours"), 0.0)
        cutoff = int((self.now_fn() - window * 3600.0) * 1000)
        # Scoped: AND tenant_id = ?. Unscoped: no predicate at all, which is the
        # single-tenant operator's view. Both are bound parameters — the SQL is
        # a fixed string, so the AST splice guard (SEC-A3-10) sees nothing to
        # flag and there is no string-concatenation shape to get wrong.
        params: list = [cutoff, tenant, tenant]
        by_kind = {
            r["kind"]: {
                "count": int(r["n"]),
                "avg_ms": round(r["avg_ms"], 2) if r["avg_ms"] is not None else None,
                "max_ms": round(r["max_ms"], 2) if r["max_ms"] is not None else None,
            }
            for r in self.conn.execute(
                "SELECT kind, COUNT(*) AS n, AVG(took_ms) AS avg_ms, MAX(took_ms) AS max_ms "
                "FROM queries WHERE created_ms >= ? "
                "AND (? IS NULL OR tenant_id = ?) GROUP BY kind",
                params,
            )
        }
        top_queries = [
            {"query": r["query"], "count": int(r["n"])}
            for r in self.conn.execute(
                "SELECT query, COUNT(*) AS n FROM queries "
                "WHERE created_ms >= ? AND (? IS NULL OR tenant_id = ?) "
                "GROUP BY query ORDER BY n DESC, query LIMIT 10",
                params,
            )
        ]
        # COUNT from the same predicate, so `total` cannot drift from by_kind.
        total = int(self.conn.execute(
            "SELECT COUNT(*) FROM queries WHERE created_ms >= ? "
            "AND (? IS NULL OR tenant_id = ?)",
            params,
        ).fetchone()[0])
        return {"window_hours": window, "tenant": tenant, "total": total,
                "by_kind": by_kind, "top_queries": top_queries}

    @_serialized
    def schema(self, tenant: str = "default") -> dict:
        """Introspection for the `search` escape hatch (E-06): tables, notes,
        and example queries. Every example is a statement the read-only
        authorizer actually accepts, so agents can copy-run them.

        Takes a tenant because after ADR-08 W3-3 the lexical index is per-tenant,
        so the example that names it is only valid for the tenant asked about."""
        rows = [
            {"name": str(r["name"]), "sql": str(r["sql"])}
            for r in self.conn.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            )
        ]
        # ADR-08 / W3-3: drop the per-tenant FTS *shadow* tables
        # (`fts_default_content`, `_data`, `_idx`, `_docsize`, `_config`) while
        # keeping the real `fts_<tenant>` index. A name pattern cannot do this:
        # the tenant charset includes `_`, so a tenant named `acme_prod` is
        # shaped exactly like a shadow table. The DDL is the discriminator —
        # only a real index carries CREATE VIRTUAL TABLE.
        tables = [
            t for t in rows
            if not t["name"].startswith("fts_")
            or "CREATE VIRTUAL TABLE" in (t["sql"] or "")
        ]
        live = "deleted_ms IS NULL AND superseded_by IS NULL"
        # ADR-08 / W3-3: there is no longer one `memory_fts`. `schema()` feeds
        # the `search` escape hatch, so its notes and examples must name a table
        # that actually exists — the caller's own tenant's — or every copy-runnable
        # example is a syntax error against the shipped schema.
        fts = self._fts_table(tenant)
        fts_bare = fts.strip('"')
        return {
            "schema_version": SCHEMA_VERSION,
            "tables": tables,
            # Named edge-label vocabulary (labels.py): free-form labels stay
            # legal, but agents converge on these names so
            # `related(label=...)` finds what `link` wrote. Advisory only.
            "edge_label_presets": [
                {"label": name, "meaning": meaning}
                for name, meaning in EDGE_LABEL_PRESETS.items()
            ],
            "notes": {
                "memories": (
                    "one row per memory; kind is episodic|semantic|procedural; "
                    "metadata and trigger_patterns are JSON strings; soft "
                    f"delete via deleted_ms, supersession via superseded_by; "
                    f"live rows satisfy: {live}"
                ),
                fts_bare: (
                    f"FTS5 index over memories.content for tenant {tenant!r} "
                    f"(porter unicode61); query with {fts_bare} MATCH ?. Each "
                    "tenant has its own index, so bm25 is scored within one "
                    "tenant's corpus."
                ),
                "edges": (
                    "graph links between memory ids; PK (src, dst, label); "
                    "FK cascade on memory delete"
                ),
                "meta": "internal key/value state (embedder identity, index flags)",
                "queries": (
                    "opt-in query log (config query_log); aggregate with "
                    "`omnidb-server query-stats`"
                ),
            },
            "examples": [
                f"SELECT id, kind, substr(content, 1, 80) AS preview FROM memories "
                f"WHERE {live} ORDER BY created_ms DESC LIMIT 10",
                f"SELECT kind, COUNT(*) AS n FROM memories WHERE {live} GROUP BY kind",
                f"SELECT rowid, bm25({fts_bare}) AS rank FROM {fts_bare} "
                f"WHERE {fts_bare} MATCH 'query' ORDER BY rank LIMIT 10",
                "SELECT e.src, e.dst, e.label FROM edges e LIMIT 20",
                "SELECT key, value FROM meta LIMIT 20",
                "SELECT kind, COUNT(*) AS n, AVG(took_ms) AS avg_ms FROM queries "
                "GROUP BY kind",
            ],
        }

    @_serialized
    def graph_ranking(self, seed_ids: list[int], *, kind: str | None,
                      agent_id: str | None, tenant: str = "default",
                      depth: int = 2, budget: int = 256,
                      as_of: int | None = None) -> list[int]:
        """Ranked ids reachable from `seed_ids`, best first. Seeds excluded.

        The graph leg's SQL half; the ranking is `graph_leg.graph_expand`, which
        is pure and bounded. This method materialises a *fenced adjacency* and
        hands it over, so the leg's cost is capped by `budget` rather than by
        graph size — the property that makes it affordable where whole-graph
        PPR was not (measured: 9.26 s at 200k nodes, versus ~0.002 s here).

        Fencing is stricter than `related()`, deliberately. `edges` carries no
        `tenant_id` column (migration 4 adds one to `memories` and `queries`
        only), so every row here joins `memories` **twice** and fences both
        endpoints. `link()` refuses a cross-tenant edge, but `import_jsonl`
        re-checks neither, and direct SQL does not either — so the fence here is
        what actually holds on a home with a bad historical edge.

        Returns `[]` for every degenerate case (no seeds, no edges, everything
        out of scope, a failed query). This leg is additive and must never
        fail a read.
        """
        from .graph_leg import graph_expand, graph_seed_masses

        seeds = [int(m) for m in dict.fromkeys(seed_ids) if int(m) > 0]
        if not seeds or budget < 1:
            return []
        depth = max(1, min(int(depth), _GRAPH_MAX_DEPTH))
        budget = max(1, min(int(budget), _GRAPH_MAX_BUDGET))

        adjacency = self._graph_adjacency(seeds, kind=kind, agent_id=agent_id,
                                         tenant=tenant, depth=depth, as_of=as_of)
        if not adjacency:
            return []
        # Score-weighted restart masses from the fused ranking. `rrf_k` plays two
        # roles here -- rank smoothing and seed-mass decay -- which is named
        # rather than buried: an operator tuning it tunes both.
        masses = graph_seed_masses({m: 1.0 for m in seeds}, seeds,
                                   rrf_k=self.cfg.rrf_k)
        return graph_expand(masses, adjacency, decay=self.cfg.graph_decay,
                            budget=budget)

    @property
    def graph_enabled(self) -> bool:
        """Is the graph leg active? Yes iff graph_weight > 0."""
        return self.cfg.graph_weight > 0.0

    def _graph_adjacency(self, seeds: list[int], *, kind: str | None,
                         agent_id: str | None, tenant: str,
                         depth: int, as_of: int | None = None) -> dict[int, set[int]]:
        """Bounded, fenced adjacency around `seeds`, level by level.

        Probes `edges` per direction per level rather than with one `OR`, so
        each statement is a PK or `edges_dst` range scan instead of an
        `OR`-joined predicate SQLite may satisfy with a full table scan. The
        bound is a row count on a fixed-shape statement, not a depth argument:
        a single hub with 10,000 neighbours materialises 10,000 rows at depth 1
        under a recursive CTE regardless of any depth cap, whereas `LIMIT` stops
        the work before the next level begins.

        `ORDER BY src, dst` is a total order, so a `LIMIT` cut is reproducible
        run to run — which the determinism property requires and a CTE with a
        trailing `LIMIT` does not guarantee.
        """
        adjacency: dict[int, set[int]] = {}
        frontier = set(seeds)
        seen = set(seeds)
        # Both edge directions are written out rather than looped over a
        # ("src", "dst") tuple. A loop variable spliced into SQL is safe here --
        # the tuple is a literal of two identifiers this method never takes as
        # input -- but it is not *provably* so, and the AST splice guard
        # (SEC-A3-10) fails closed on exactly that. Unrolled, every identifier
        # in the statement is a literal, so the guard can verify the whole thing
        # and no allowlist entry is needed.
        probe = """
            FROM edges e
            CROSS JOIN memories ma ON ma.id = e.{side}
              AND ma.tenant_id = ?
              AND ma.deleted_ms IS NULL AND ma.superseded_by IS NULL
              AND (? IS NULL OR ma.kind = ?)
              AND (? IS NULL OR ma.agent_id = ?)
              AND (? IS NULL OR ma.created_ms <= ?)
            CROSS JOIN memories mb ON mb.id = e.{other}
              AND mb.tenant_id = ?
              AND mb.deleted_ms IS NULL AND mb.superseded_by IS NULL
              AND (? IS NULL OR mb.kind = ?)
              AND (? IS NULL OR mb.agent_id = ?)
              AND (? IS NULL OR mb.created_ms <= ?)
            WHERE e.{side} IN ({placeholders})
            ORDER BY a, b
            LIMIT ?
        """
        # CROSS JOIN (not JOIN): pins the join order so SQLite probes `edges`
        # by its PK / edges_dst index for the seed set first, then PK-lookups
        # both memory endpoints. Plain JOIN let the planner start from the
        # tenant memories scan and re-scan the dst side per seed -- measured
        # 12.8 ms/probe on an empty graph at 1,200 memories (a full tenant
        # scan per seed), which became the dominant recall cost once the leg
        # shipped on by default. CROSS JOIN: 0.27 ms/probe, same rows.
        select = "SELECT e.{side} AS a, e.{other} AS b "
        try:
            for _level in range(depth):
                if not frontier:
                    break
                nxt: set[int] = set()
                for side, other in (("src", "dst"), ("dst", "src")):
                    for part in _id_chunks(sorted(frontier), self._id_batch()):
                        placeholders = ",".join("?" * len(part))
                        rows = self.conn.execute(
                            select.format(side=side, other=other)
                            + probe.format(side=side, other=other,
                                           placeholders=placeholders),
                            [tenant, kind, kind, agent_id, agent_id, as_of, as_of,
                             tenant, kind, kind, agent_id, agent_id, as_of, as_of,
                             *part, _GRAPH_MAX_EDGES_PER_PROBE],
                        ).fetchall()
                        for row in rows:
                            a, b = int(row["a"]), int(row["b"])
                            adjacency.setdefault(a, set()).add(b)
                            if b not in seen:
                                seen.add(b)
                                nxt.add(b)
                if len(seen) > _GRAPH_MAX_NODES:
                    break
                frontier = nxt
        except sqlite3.Error as exc:
            # Narrowed deliberately: server.py:257-266 narrows the same way,
            # because a bare handler laundered a programming error into a silent
            # downgrade (F13). The leg is additive, so degrading beats failing
            # a read.
            print(f"omnidb-server: graph leg unavailable ({exc}); "
                  f"continuing without it", file=sys.stderr)
            return {}
        return adjacency

    def _home(self) -> Path:
        return Path(self.conn.execute("PRAGMA database_list").fetchone()[2]).parent

    def _fts_table(self, tenant: str) -> str:
        """The quoted FTS table name for `tenant`, created on demand.

        Every FTS site routes through here rather than naming a table itself.
        Two reasons this is one method rather than a lookup at each call site:

        - **Fail-closed.** A tenant with no registration gets its table created
          before the statement runs, so a write can never land in a table nobody
          reads and a read can never hit a missing table.
        - **Fail-safe on identifiers.** The name is derived by
          `tenant_schema.fts_table_name`, which validates the tenant first, so
          the runtime table name in the SQL that follows cannot carry a quote or
          a path separator (ADR-08's identifier-safety rule).

        Deliberately NOT `tenant_schema.register_and_create`: that opens its own
        transaction and commits, which would end the caller's transaction in the
        middle of a batch write — the marker row would be committed while the
        row that triggered it rolled back. Here the caller holds `self._op_lock`
        (every public method is `@_serialized`), so the check-then-create is
        atomic against other store operations, and the create joins the caller's
        transaction so marker and table land together.
        """
        from .tenant_schema import fts_table_name

        table = fts_table_name(tenant)
        if self.conn.execute(
            "SELECT 1 FROM meta WHERE key = ?", (f"tenant_fts:{tenant}",)
        ).fetchone() is None:
            self.conn.execute(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING fts5("
                f"content, tokenize='{_TENANT_FTS_TOKENIZER}')"
            )
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, '1') "
                "ON CONFLICT(key) DO NOTHING",
                (f"tenant_fts:{tenant}",),
            )
        return table

    def _fts_table_existing(self, tenant: str) -> str | None:
        """The tenant's FTS table name if registered, else None. Never writes.

        The read counterpart to `_fts_table`. A read that resolves a table must
        not create one: `recall` on an empty home would otherwise run DDL, turn
        a read into a write, and dirty a home that a read-only diagnostic opened
        purely to inspect.

        Returns None when the tenant has no table, and the caller skips the
        lexical leg rather than querying a table that does not exist — which is
        also the right retrieval behaviour: with no postings there is nothing
        for the sparse leg to contribute.
        """
        from .tenant_schema import fts_table_name

        if self.conn.execute(
            "SELECT 1 FROM meta WHERE key = ?", (f"tenant_fts:{tenant}",)
        ).fetchone() is None:
            return None
        return fts_table_name(tenant)

    @_serialized
    def close(self) -> None:
        if self._closed:
            return  # exactly-once: racing/duplicate closes are no-ops
        # Mark closed before flushing so a racing operation fails typed
        # (StoreError from the _serialized gate) instead of hitting a
        # half-closed connection; in-flight operations hold _op_lock and
        # finish before this runs.
        self._closed = True
        try:
            # AUDIT-I02: a read-only diagnostic store must never flush.
            if not self._read_only:
                self.flush()
                # A PASSIVE checkpoint is permitted to no-op and never
                # truncates, so the WAL keeps a complete plaintext copy of
                # everything written this session — including rows an operator
                # purged and believes are erased. TRUNCATE resets the file to
                # zero length; it fails harmlessly if another connection is
                # still reading the home, which is the same case PASSIVE
                # tolerated (audit R6/erasure).
                try:
                    self.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
                except sqlite3.OperationalError:
                    pass  # a concurrent reader blocks it; nothing to do
        finally:
            self.conn.close()


def _classify_sqlite_error(exc: sqlite3.DatabaseError) -> tuple[str, str]:
    msg = str(exc)
    if "not authorized" in msg:
        return "statement rejected: only read-only queries are allowed", E_READ_ONLY
    if "interrupted" in msg:
        return f"query aborted: {msg}", E_TIMEOUT
    if "no such table" in msg:
        return f"query aborted: {msg}", E_TABLE_NOT_FOUND
    if "no such column" in msg:
        return f"query aborted: {msg}", E_COLUMN_NOT_FOUND
    return f"query aborted: {msg}", E_INTERNAL
