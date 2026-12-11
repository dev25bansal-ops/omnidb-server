"""Unit pins for the LongMemEval retrieval harness (bench/longmemeval_retrieval.py).

Dataset-free: pins metric math, the haystack timestamp parser, session-text
rendering, and the abstention/no-evidence exclusion rules.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "longmemeval_retrieval",
    Path(__file__).resolve().parents[1]
    / "bench" / "longmemeval_retrieval.py")
lme = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(lme)


def test_metrics_first_hit_and_mrr():
    out = lme._metrics([1, 3, 0, 10], [0.5, 1.0, 0.0, 0.5], [1.0, 1.0, 0.0, 0.5])
    assert out["n"] == 4
    assert out["hit@1"] == pytest.approx(0.25)
    assert out["hit@5"] == pytest.approx(0.5)
    assert out["hit@10"] == pytest.approx(0.75)
    assert out["recall@5"] == pytest.approx(0.5)
    assert out["recall@10"] == pytest.approx(0.625)
    assert out["mrr"] == pytest.approx((1 + 1 / 3 + 0 + 0.1) / 4, abs=1e-4)


def test_metrics_empty_is_zeroed():
    assert lme._metrics([], [], [])["n"] == 0


@pytest.mark.parametrize("text", [
    "2023/05/20 (Sat) 02:21",
    "2023-05-20T02:21:00",
    "2023/05/20 02:21:00",
])
def test_haystack_timestamp_parser(text):
    assert lme._parse_ts_ms(text) is not None


def test_timestamp_parser_rejects_garbage():
    assert lme._parse_ts_ms("soon") is None
    assert lme._parse_ts_ms(None) is None
    assert lme._parse_ts_ms(12345) is None


def test_session_text_renders_role_lines():
    turns = [
        {"role": "user", "content": "  hello there "},
        {"role": "assistant", "content": "hi!"},
        {"role": "user", "content": ""},
        "not a dict",
    ]
    assert lme._session_text(turns) == "user: hello there\nassistant: hi!"


def _instance(qid="q1", qtype="single-session-user", answer_sessions=("s1",)):
    return {
        "question_id": qid,
        "question_type": qtype,
        "question": "What is the cache TTL?",
        "answer": "thirty seconds",
        "question_date": "2023/05/21 (Sun) 10:00",
        "haystack_session_ids": ["s1", "s2"],
        "haystack_dates": ["2023/05/20 (Sat) 02:21", "2023/05/20 (Sat) 03:00"],
        "haystack_sessions": [
            [{"role": "user", "content": "the cache TTL is thirty seconds"},
             {"role": "assistant", "content": "noted"}],
            [{"role": "user", "content": "unrelated chatter about lunch"}],
        ],
        "answer_session_ids": list(answer_sessions),
    }


def test_abstention_and_no_evidence_excluded_and_counted(tmp_path):
    dataset = [
        _instance(),
        _instance(qid="q2_abs", answer_sessions=("s2",)),  # abstention: skip
        _instance(qid="q3", answer_sessions=()),            # no evidence: skip
    ]
    report = lme.evaluate(dataset, home_root=tmp_path)
    assert report["totals"]["evaluated"] == 1
    assert report["totals"]["skipped_abstention"] == 1
    assert report["totals"]["skipped_no_evidence"] == 1
    assert report["totals"]["sessions_ingested"] == 2
    assert report["by_type"]["single-session-user"]["n"] == 1


def test_report_records_embedder_and_progress(tmp_path, capsys):
    report = lme.evaluate([_instance()], home_root=tmp_path, progress_every=1)
    assert report["embedder"] == "hashing-v1"
    err = capsys.readouterr().err
    assert "[longmemeval] records=1" in err
    assert "evaluated=1" in err


def test_no_progress_by_default(tmp_path, capsys):
    lme.evaluate([_instance()], home_root=tmp_path)
    assert "[longmemeval]" not in capsys.readouterr().err
