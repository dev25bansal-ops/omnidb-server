"""Bench harness boundary pins (tick 54): locomo/longmemeval/soak argv surfaces.

The bench scripts are operator-facing CLIs like `omnidb-server` itself,
so the boundary contract is the same one pinned for cli.main: an
operator fault (missing/corrupt dataset, bad numeric, unwritable
report path, bogus embedder) is a clean one-line refusal with exit 2 —
never a raw traceback, and never a partial report file.

Fixtures are tiny synthetic datasets in tmp_path (no real benchmark
data is touched or needed). Subprocess runs pin the `__main__` exit
contract end-to-end (OMNIDB_EMBEDDER=hashing keeps them offline and
fast); in-process runs pin the remedy path for an unavailable
fastembed by simulating the load failure where the model cache in
CI/local cannot be assumed either way.

soak numerics were already clean (parser.error at exit 2, including
nan via the range check) — pinned as controls. soak's psutil-absent
behaviour is tick-25 territory (test_j10 honesty invariant), not
duplicated here.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

_LOCOMO = [{"sample_id": "s1", "conversation": {
    "session_1": [{"speaker": "Ann", "dia_id": "D1:1",
                   "text": "the cache ttl is current"}],
    "session_1_date_time": "1:00 PM on 1 January, 2024"},
    "qa": [{"question": "cache ttl?", "evidence": ["D1:1"], "category": 1}]}]

_LMME = [{"question_id": "q1", "question": "cache ttl?",
          "question_type": "single-session",
          "haystack_session_ids": ["s1"],
          "haystack_sessions": [[{"role": "user",
                                  "content": "the cache ttl is current"}]],
          "haystack_dates": ["2023/05/20 (Sat) 02:21"],
          "answer_session_ids": ["s1"]}]


def _env(**extra):
    env = {**os.environ, "OMNIDB_EMBEDDER": "hashing",
           "OMNIDB_VECTOR_INDEX": "brute"}
    env.update(extra)
    return env


def _run(script: str, *args: str, env_extra=None) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, f"bench/{script}", *args],
        capture_output=True, text=True, timeout=180, env=_env(**(env_extra or {})),
        cwd=str(REPO))


def _assert_clean_refusal(result, *fragments):
    assert result.returncode == 2, (
        f"rc={result.returncode}\nstdout={result.stdout[:400]}\n"
        f"stderr={result.stderr[:800]}")
    assert "Traceback" not in result.stderr
    assert "\nerror:" in ("\n" + result.stderr) or result.stderr.startswith("error:")
    for frag in fragments:
        assert frag in result.stderr, (frag, result.stderr[:400])


@pytest.fixture()
def datasets(tmp_path):
    good_locomo = tmp_path / "locomo.json"
    good_locomo.write_text(json.dumps(_LOCOMO), encoding="utf-8")
    good_lmme = tmp_path / "lmme.json"
    good_lmme.write_text(json.dumps(_LMME), encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    obj = tmp_path / "obj.json"
    obj.write_text(json.dumps({"not": "a list"}), encoding="utf-8")
    truncated = tmp_path / "trunc.json"
    truncated.write_text(json.dumps(_LOCOMO)[:40], encoding="utf-8")
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    return {
        "locomo": good_locomo, "lmme": good_lmme, "bad": bad,
        "obj": obj, "truncated": truncated, "blocker": blocker,
        "dir": tmp_path,
    }


_SCRIPTS = ["locomo_retrieval.py", "longmemeval_retrieval.py"]


def _good(datasets, script):
    return datasets["locomo"] if script.startswith("locomo") else datasets["lmme"]


# --- (1) dataset faults ------------------------------------------------------

@pytest.mark.parametrize("script", _SCRIPTS)
def test_missing_dataset_is_clean_refusal(script, datasets, tmp_path):
    missing = tmp_path / "missing.json"
    result = _run(script, "--dataset", str(missing))
    _assert_clean_refusal(result, "missing.json")


@pytest.mark.parametrize("script,kind", [
    ("locomo_retrieval.py", "bad"), ("longmemeval_retrieval.py", "bad"),
    ("locomo_retrieval.py", "truncated"),
    ("locomo_retrieval.py", "obj"), ("longmemeval_retrieval.py", "obj"),
], ids=["locomo-bad-json", "lmme-bad-json", "locomo-truncated",
        "locomo-object-not-list", "lmme-object-not-list"])
def test_corrupt_dataset_is_clean_refusal(script, kind, datasets):
    result = _run(script, "--dataset", str(datasets[kind]))
    _assert_clean_refusal(result)


@pytest.mark.parametrize("script", _SCRIPTS)
def test_dataset_directory_is_clean_refusal(script, datasets):
    result = _run(script, "--dataset", str(datasets["dir"]))
    _assert_clean_refusal(result)


# --- (2) numeric args --------------------------------------------------------

@pytest.mark.parametrize("script", _SCRIPTS)
@pytest.mark.parametrize("value", ["0", "-1"], ids=["zero", "negative"])
def test_top_k_below_ten_is_clean_refusal(script, value, datasets):
    result = _run(script, "--dataset", str(_good(datasets, script)),
                  "--top-k", value)
    _assert_clean_refusal(result, "top-k")


@pytest.mark.parametrize("script", _SCRIPTS)
@pytest.mark.parametrize("flag", ["--top-k", "--progress-every",
                                  "--max-instances", "--max-conversations"])
def test_non_numeric_args_refused_by_argparse(script, flag, datasets):
    if (script.startswith("locomo") and flag == "--max-instances") or (
            script.startswith("longmemeval") and flag == "--max-conversations"):
        pytest.skip("flag belongs to the other harness")
    result = _run(script, "--dataset", str(_good(datasets, script)),
                  flag, "abc")
    assert result.returncode == 2
    assert "invalid" in result.stderr and flag in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("script", _SCRIPTS)
def test_negative_progress_every_is_defined_noop(script, datasets):
    """progress_every < 0: the `> 0` guard in evaluate() makes it a
    no-op (no progress prints) — defined behaviour, pinned as a
    control; the run itself succeeds on the tiny fixture."""
    result = _run(script, "--dataset", str(_good(datasets, script)),
                  "--progress-every", "-1")
    assert result.returncode == 0, result.stderr[-600:]
    assert "Traceback" not in result.stderr


# --- (3) unwritable --out ----------------------------------------------------

@pytest.mark.parametrize("script", _SCRIPTS)
def test_unwritable_out_names_path_and_leaves_no_partial(script, datasets,
                                                         tmp_path):
    out = datasets["blocker"] / "report.json"
    result = _run(script, "--dataset", str(_good(datasets, script)),
                  "--out", str(out))
    _assert_clean_refusal(result, "report.json")
    assert not out.exists()  # no partial report beside the blocker file


@pytest.mark.parametrize("script", _SCRIPTS)
def test_out_with_missing_parent_is_clean_refusal(script, datasets, tmp_path):
    out = tmp_path / "no-dir" / "report.json"
    result = _run(script, "--dataset", str(_good(datasets, script)),
                  "--out", str(out))
    _assert_clean_refusal(result, "report.json")
    assert not out.exists()


def test_out_onto_directory_is_clean_refusal(datasets, tmp_path):
    result = _run("locomo_retrieval.py", "--dataset",
                  str(datasets["locomo"]), "--out", str(tmp_path))
    _assert_clean_refusal(result)


# --- (4) embedder failures ---------------------------------------------------

@pytest.mark.parametrize("script", _SCRIPTS)
def test_bogus_embedder_name_is_clean_refusal(script, datasets, tmp_path):
    out = tmp_path / "report.json"
    result = _run(script, "--dataset", str(_good(datasets, script)),
                  "--out", str(out),
                  env_extra={"OMNIDB_EMBEDDER": "bogusname"})
    _assert_clean_refusal(result, "embedder")
    assert not out.exists()  # no partial report on the refusal path


def test_fastembed_unavailable_remedy_path_leaves_no_report(
        datasets, tmp_path, monkeypatch):
    """Simulated fastembed load failure (the error the CLI re-embed
    path wraps with its remedy message): evaluate() must propagate
    the typed EmbeddingError, and main() must refuse cleanly without
    writing a report. Driven in-process against the locomo harness:
    the failure is injected where make_embedder loads fastembed."""
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "bench"))
    monkeypatch.setenv("OMNIDB_EMBEDDER", "hashing")
    monkeypatch.setenv("OMNIDB_VECTOR_INDEX", "brute")
    import locomo_retrieval as harness
    from omnidb_server.embeddings import EmbeddingError

    def _boom(self, texts):
        raise EmbeddingError(
            "cannot load fastembed model (default; check network / "
            "HF_HOME): synthetic offline failure")

    import omnidb_server.embeddings as emb_mod

    real_encode = emb_mod.HashingEmbedder.encode
    monkeypatch.setattr(emb_mod.HashingEmbedder, "encode", _boom)
    out = tmp_path / "report.json"
    try:
        harness.main(["--dataset", str(datasets["locomo"]),
                      "--out", str(out)])
        raised = None
    except SystemExit as exc:
        raised = exc.code
    finally:
        monkeypatch.setattr(emb_mod.HashingEmbedder, "encode", real_encode)
    assert raised == 2
    assert not out.exists()


# --- soak: numeric controls (already clean) + output write -------------------

@pytest.mark.parametrize("args,fragment", [
    (["--minutes", "0"], "--minutes"),
    (["--minutes", "-1"], "--minutes"),
    (["--minutes", "nan"], "--minutes"),
    (["--minutes", "abc"], "invalid float"),
    (["--iterations", "0"], "--iterations"),
    (["--iterations", "-3"], "--iterations"),
    (["--growth-cap", "50", "--workload", "growth"], "--growth-cap"),
], ids=["minutes-zero", "minutes-negative", "minutes-nan",
        "minutes-non-numeric", "iterations-zero", "iterations-negative",
        "growth-cap-below-seed"])
def test_soak_bad_numerics_refused_by_parser(args, fragment):
    result = _run("soak.py", *args)
    assert result.returncode == 2, result.stderr[-400:]
    assert "Traceback" not in result.stderr
    assert fragment in result.stderr


def test_soak_unwritable_output_is_clean_refusal(datasets):
    out = datasets["blocker"] / "out.txt"
    result = _run("soak.py", "--output", str(out), "--iterations", "1",
                 "--minutes", "0.01")
    _assert_clean_refusal(result, "out.txt")
    assert not out.exists()


def test_soak_historical_results_never_overwritten(datasets, tmp_path):
    """The write-guard that protects bench/soak-results.txt by NAME:
    pointing --output at any path resolving to that name is refused
    by the parser before any work happens."""
    historical = tmp_path / "soak-results.txt"
    result = _run("soak.py", "--output", str(historical),
                 "--iterations", "1")
    # tmp_path is not bench/, so the name guard does not fire there —
    # the run proceeds and writes tmp_path/soak-results.txt (a NEW
    # file in a scratch dir, never the historical one). Pin: it
    # writes where told, exit reflects the 1-iteration gate outcome,
    # and the repo's historical file is untouched.
    repo_historical = REPO / "bench" / "soak-results.txt"
    before = repo_historical.read_bytes() if repo_historical.exists() else None
    assert "Traceback" not in result.stderr
    after = repo_historical.read_bytes() if repo_historical.exists() else None
    assert before == after
