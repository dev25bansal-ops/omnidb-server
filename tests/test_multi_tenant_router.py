"""Boundary pins for the vector index entry points (vector_index.py).

Every public entry point — BruteForceIndex, HnswlibIndex,
MultiTenantIndexRouter, open_vector_index — must surface bad input as
VectorIndexError (the module's typed taxonomy, which the CLI handles and
the store-open fallbacks catch), never as a raw numpy broadcast error or
hnswlib RuntimeError/TypeError. Router tenant validation (TenantError) is
the one deliberate non-VectorIndexError surface.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest

from omnidb_server.tenancy import TenantError
from omnidb_server.vector_index import (
    BruteForceIndex,
    HnswlibIndex,
    MultiTenantIndexRouter,
    VectorIndexError,
    make_multi_tenant_router,
    open_vector_index,
)


def _vecs(*rows):
    import numpy as np
    return np.asarray(rows, dtype=np.float32)


@pytest.mark.parametrize("dim", [0, -1, "4", 4.5, None, True], ids=[
    "zero", "negative", "str", "float", "none", "bool",
])
def test_brute_ctor_rejects_bad_dim(tmp_path, dim):
    with pytest.raises(VectorIndexError):
        BruteForceIndex(tmp_path / "b.npz", dim)


@pytest.mark.parametrize("dim", [0, -1, "4", 4.5, None, True], ids=[
    "zero", "negative", "str", "float", "none", "bool",
])
def test_hnsw_ctor_rejects_bad_dim(tmp_path, dim):
    pytest.importorskip("hnswlib")

    with pytest.raises(VectorIndexError):
        HnswlibIndex(tmp_path / "h.hnsw", dim)


@pytest.mark.parametrize("dim", [0, -1, "4", None], ids=[
    "zero", "negative", "str", "none",
])
def test_router_ctor_rejects_bad_dim(tmp_path, dim):
    with pytest.raises(VectorIndexError):
        MultiTenantIndexRouter(tmp_path, dim)


@pytest.mark.parametrize("kind", ["bogus", "", None, 42], ids=[
    "bogus", "empty", "none", "int",
])
def test_open_vector_index_rejects_bad_kind(tmp_path, kind):

    with pytest.raises(VectorIndexError):
        open_vector_index(tmp_path, kind, 4, 0)


@pytest.fixture
def _brute(tmp_path):
    index = BruteForceIndex(tmp_path / "b.npz", 4)
    index.add([1, 2], _vecs([1, 0, 0, 0], [0, 1, 0, 0]))
    return index


def test_brute_add_rejects_dim_mismatch(_brute):
    with pytest.raises(VectorIndexError, match="dim"):
        _brute.add([3], _vecs([1, 0, 0]))


def test_brute_add_rejects_length_mismatch(_brute):
    with pytest.raises(VectorIndexError, match="ids/vecs"):
        _brute.add([4, 5], _vecs([1, 0, 0, 0]))


def test_brute_add_rejects_non_int_ids(_brute):
    with pytest.raises(VectorIndexError, match="ids"):
        _brute.add(["a"], _vecs([1, 0, 0, 0]))


def test_brute_update_rejects_bad_dim_and_id(_brute):
    with pytest.raises(VectorIndexError, match="dim"):
        _brute.update(1, _vecs([1, 0, 0])[0])
    with pytest.raises(VectorIndexError, match="id"):
        _brute.update("x", _vecs([1, 0, 0, 0])[0])


def test_brute_remove_rejects_non_int_ids(_brute):
    with pytest.raises(VectorIndexError, match="ids"):
        _brute.remove(["x"])


def test_brute_query_rejects_bad_shape(_brute):
    import numpy as np

    with pytest.raises(VectorIndexError, match="dim"):
        _brute.query(np.zeros(3, dtype=np.float32), 2)
    with pytest.raises(VectorIndexError, match="dim"):
        _brute.query(np.zeros((2, 4), dtype=np.float32), 2)


@pytest.fixture
def _hnsw(tmp_path):
    pytest.importorskip("hnswlib")

    index = HnswlibIndex(tmp_path / "h.hnsw", 4, count_hint=16)
    index.add([1, 2], _vecs([1, 0, 0, 0], [0, 1, 0, 0]))
    return index


def test_hnsw_add_rejects_dim_mismatch(_hnsw):
    with pytest.raises(VectorIndexError, match="dim"):
        _hnsw.add([3], _vecs([1, 0, 0]))


def test_hnsw_add_rejects_length_mismatch(_hnsw):
    with pytest.raises(VectorIndexError, match="ids/vecs"):
        _hnsw.add([4, 5], _vecs([1, 0, 0, 0]))


def test_hnsw_add_rejects_non_int_ids(_hnsw):
    with pytest.raises(VectorIndexError, match="ids"):
        _hnsw.add(["a"], _vecs([1, 0, 0, 0]))


def test_hnsw_update_rejects_bad_dim(_hnsw):
    with pytest.raises(VectorIndexError, match="dim"):
        _hnsw.update(1, _vecs([1, 0, 0])[0])


def test_hnsw_query_rejects_bad_dim(_hnsw):
    import numpy as np

    with pytest.raises(VectorIndexError, match="dim"):
        _hnsw.query(np.zeros(3, dtype=np.float32), 2)


def test_hnsw_ef_search_is_clamped_not_rejected(tmp_path):
    """ef<=0 has a documented floor (max(ef, 16)) — not an error surface."""
    pytest.importorskip("hnswlib")

    index = HnswlibIndex(tmp_path / "e.hnsw", 4, ef_search=0)
    index.add([1], _vecs([1, 0, 0, 0]))
    assert index.query(_vecs([1, 0, 0, 0])[0], 1)


def test_router_add_bad_dim_surfaces_vector_index_error(tmp_path):
    router = MultiTenantIndexRouter(tmp_path, 4, kind="brute")
    with pytest.raises(VectorIndexError):
        router.add([9], _vecs([1, 0, 0]), tenant="acme")


@pytest.mark.parametrize("tenant", ["", None, 42], ids=[
    "empty", "none", "int",
])
def test_router_rejects_non_string_tenant(tmp_path, tenant):
    router = MultiTenantIndexRouter(tmp_path, 4, kind="brute")
    with pytest.raises(TenantError):
        router.add([1], _vecs([1, 0, 0, 0]), tenant=tenant)




class TestMultiTenantIndexRouterBasics:
    """Basic correctness: adding/removing/querying per tenant."""

    def test_router_empty_state(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=512, kind="brute")
            assert router.kind == "multi"
            assert router.active_count() == 0
            assert len(router.indexed_ids()) == 0
            assert router.backend_count == 0

    def test_router_single_tenant_add_query(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=3, kind="brute")
            # Add 5 vectors for tenant A
            ids_a = [1, 2, 3, 4, 5]
            vecs_a = np.random.randn(5, 3).astype("float32")
            # L2-normalize for cosine simulation
            vecs_a = vecs_a / np.linalg.norm(vecs_a, axis=1, keepdims=True)
            router.add(ids_a, vecs_a, tenant="a")
            # Verify state
            assert router.backend_count == 1
            assert router.active_count("a") == 5
            assert router.active_count() == 5
            assert set(router.indexed_ids("a")) == {1, 2, 3, 4, 5}
            # Query top-3
            qvec = np.random.randn(3).astype("float32")
            results = router.query(qvec, k=3, tenant="a")
            assert len(results) == 3
            assert all(isinstance(mid, int) for mid, _score in results)

    def test_router_two_tenants_isolation(self):
        """Confirm tenants' vectors are kept separate."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=3, kind="brute")
            # Tenant A
            ids_a = [1, 2, 3]
            vecs_a = np.ones((3, 3), dtype="float32")
            router.add(ids_a, vecs_a, tenant="a")
            # Tenant B
            ids_b = [10, 20]
            vecs_b = np.ones((2, 3), dtype="float32") * 2
            router.add(ids_b, vecs_b, tenant="b")
            # Each sees only its own
            assert router.active_count("a") == 3
            assert router.active_count("b") == 2
            assert router.active_count() == 5
            assert set(router.indexed_ids("a")) == {1, 2, 3}
            assert set(router.indexed_ids("b")) == {10, 20}
            # Aggregated IDs combine both
            combined = router.indexed_ids()
            assert combined == {1, 2, 3, 10, 20}

    def test_router_update_remove(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=3, kind="brute")
            ids = [1, 2, 3]
            vecs = np.random.randn(3, 3).astype("float32")
            router.add(ids, vecs, tenant="test")
            # Update
            new_vec = np.ones(3, dtype="float32")
            router.update(2, new_vec, tenant="test")
            # Remove
            router.remove([1], tenant="test")
            assert router.active_count("test") == 2
            assert set(router.indexed_ids("test")) == {2, 3}

    def test_router_persist_load_roundtrip(self):
        """Verify persistence actually writes/reads sidecar files."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router1 = MultiTenantIndexRouter(home, dim=3, kind="brute")
            ids = [1, 2]
            vecs = np.ones((2, 3), dtype="float32")
            router1.add(ids, vecs, tenant="p")
            router1.persist("p")
            # Sidecar should exist
            p_path = home / "tenant-p.npz"
            assert p_path.exists(), "persist() did not create sidecar file"
            # Reload via new router and verify all IDs are present
            router2 = MultiTenantIndexRouter(home, dim=3, kind="brute")
            assert set(router2.indexed_ids("p")) == set(ids), f"Reloaded IDs mismatch: {set(router2.indexed_ids('p'))}"


class TestMultiTenantIndexRouterEdgeCases:
    """Boundary conditions and error handling."""

    def test_router_query_k_larger_than_available(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=3, kind="brute")
            ids = [1]
            vecs = np.ones((1, 3), dtype="float32")
            router.add(ids, vecs, tenant="x")
            # Query more than available
            qvec = np.ones(3, dtype="float32")
            results = router.query(qvec, k=100, tenant="x")
            assert len(results) == 1, "Should return at most active_count items"

    def test_router_kind_mixed_backends(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            # Use brute-only mode
            router = MultiTenantIndexRouter(home, dim=3, kind="brute")
            assert router.kind == "multi"  # empty → multi
            router.add([1], np.ones((1, 3), dtype="float32"), tenant="b1")
            assert router.kind == "brute"
            # Note: currently don't add HNSW tenants, so won't test mixed

    def test_router_close(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=3, kind="brute")
            router.add([1], np.ones((1, 3), dtype="float32"), tenant="c")
            assert router.backend_count == 1
            router.close("c")  # close specific
            assert router.backend_count == 0
            # Create again
            router.get_or_create("d")
            assert router.backend_count == 1
            router.close(None)  # close all
            assert router.backend_count == 0

    def test_make_multi_tenant_router_helper(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            router = make_multi_tenant_router(Path(tmp_dir), dim=128, backend="hnsw", ef_search=32)
            assert router.dim == 128
            assert router.kind == "multi"


class TestMultiTenantIndexRouterPersistFlushing:
    """Flush/persist behavior verification."""

    def test_flush_all(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=3, kind="brute")
            router.add([1, 2], np.ones((2, 3), dtype="float32"), tenant="f1")
            router.add([10, 20], np.ones((2, 3), dtype="float32"), tenant="f2")
            router.flush_all()  # explicit flush of all
            # Both sidecars should exist
            assert (home / "tenant-f1.npz").exists()
            assert (home / "tenant-f2.npz").exists()


class TestMultiTenantIndexError:
    """MultiTenantIndexError usage and propagation."""

    def test_error_raised_on_failed_init(self):
        """A corrupt sidecar surfaces as VectorIndexError, not a raw one.

        The router does not re-wrap `VectorIndexError`. That type is the
        recoverable-signal contract from audit C6: `open_read_only_store` and
        `open_owned_store` catch exactly it to fall back to a rebuilt index, and
        wrapping it in MultiTenantIndexError turned a recoverable corrupt
        sidecar into a failed open. Any *other* failure during backend
        construction still becomes MultiTenantIndexError, so an unexpected error
        is not silently downgraded.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            (home).mkdir(parents=True, exist_ok=True)
            # A file where the sidecar's parent expects a readable index: an
            # .npz that is not a zip at all.
            (home / "tenant-f1.npz").write_bytes(b"not a zip")

            router = MultiTenantIndexRouter(home, dim=512, kind="brute")
            with pytest.raises(VectorIndexError):
                router.get_or_create("f1")

class TestTenantIdValidation:
    """A tenant id reaches a filesystem path, so it must be validated first.

    Audit finding C4: `_get_backend_for_tenant` joined the tenant straight into
    `home/tenants/<tenant>` and called `mkdir(parents=True)` with no validation.
    `get_or_create("../../escaped")` therefore created a directory *beside* the
    home. The codebase's own rule — "a tenant id reaches a filename and must not
    traverse" (tenancy.validate_tenant_id, applied by index_name and
    tenant_schema) — was simply absent here.

    The router has no production caller yet, so this is latent rather than
    live: it is the intended integration point, and shipping it unvalidated
    means the next person to wire it in inherits a path traversal.
    """

    @pytest.mark.parametrize("tenant", [
        "../../escaped",
        "..",
        "a/b",
        r"..\win",
        "",
        ".",
    ])
    def test_traversing_tenant_id_is_rejected(self, tenant):
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=512, kind="brute")
            with pytest.raises(TenantError):
                router.get_or_create(tenant)

    def test_a_rejected_tenant_creates_nothing_outside_the_home(self):
        """The refusal must happen before mkdir, not after.

        The home is nested one level down so the escape target is a path this
        test owns; scanning the shared temp directory would trip over unrelated
        leftovers from other runs.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            sandbox = Path(tmp_dir)
            home = sandbox / "home"
            home.mkdir()
            router = MultiTenantIndexRouter(home, dim=512, kind="brute")
            with pytest.raises(TenantError):
                router.get_or_create("../../escaped")
            assert sorted(p.name for p in sandbox.iterdir()) == ["home"], \
                "a rejected tenant id created a directory outside the home"
            assert list(home.iterdir()) == [], \
                "a rejected tenant id created a directory inside the home"

    def test_a_legal_tenant_id_still_works(self):
        """Validation must not break the ordinary case."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            home = Path(tmp_dir)
            router = MultiTenantIndexRouter(home, dim=512, kind="brute")
            backend = router.get_or_create("acme-corp_1")
            assert backend is not None
            # The backend is built lazily and writes nothing until persist, so
            # the property asserted here is that it resolved to the flat,
            # validated per-tenant path — not that a file appeared.
            # The router resolves its home (vector_index.py), so on macOS the
            # /var/folders tmpdir comes back under /private/var; resolve the
            # expectation the same way instead of comparing raw strings.
            assert backend.path == home.resolve() / "tenant-acme-corp_1.npz", (
                "a legal tenant id must resolve to the flat per-tenant "
                "sidecar name produced by tenancy.index_name"
            )
            router.persist("acme-corp_1")
            assert (home / "tenant-acme-corp_1.npz").exists()
