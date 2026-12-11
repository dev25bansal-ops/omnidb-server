"""Unit pins for the LoCoMo retrieval harness helpers (bench/locomo_retrieval.py).

These tests do not need the dataset: they pin metric math, the date parser,
and the adversarial-category exclusion rule that keeps the smoke numbers
honest.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "locomo_retrieval",
    Path(__file__).resolve().parents[1] / "bench" / "locomo_retrieval.py")
locomo = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(locomo)


def test_metrics_first_hit_and_mrr():
    out = locomo._metrics_for_ranks([1, 2, 5, 0, 10])
    assert out["n"] == 5
    assert out["hit@1"] == pytest.approx(0.2)
    assert out["hit@5"] == pytest.approx(0.6)
    assert out["hit@10"] == pytest.approx(0.8)
    assert out["mrr"] == pytest.approx((1 + 0.5 + 0.2 + 0 + 0.1) / 5)


def test_recall_at_k_counts_evidence_fraction():
    assert locomo._recall_at_k([1, 2, 3], {2, 9}, 2) == pytest.approx(0.5)
    assert locomo._recall_at_k([1, 2, 3], {2, 9}, 3) == pytest.approx(0.5)
    assert locomo._recall_at_k([9, 2], {2, 9}, 2) == pytest.approx(1.0)
    assert locomo._recall_at_k([], {2}, 10) == 0.0


@pytest.mark.parametrize("text", [
    "1:56 pm on 8 May, 2023",
    "8 May, 2023",
    "2023-05-08",
])
def test_session_date_parser_accepts_dataset_shapes(text):
    assert locomo._parse_session_ms(text) is not None


def test_session_date_parser_rejects_garbage():
    assert locomo._parse_session_ms("not a date") is None
    assert locomo._parse_session_ms(None) is None
    assert locomo._parse_session_ms("") is None


def test_evaluate_excludes_category5_and_empty_evidence(tmp_path):
    dataset = [{
        "sample_id": "synthetic",
        "conversation": {
            "speaker_a": "Ada",
            "speaker_b": "Grace",
            "session_1_date_time": "1:00 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Ada", "dia_id": "D1:1",
                 "text": "the cache ttl is thirty seconds"},
                {"speaker": "Grace", "dia_id": "D1:2",
                 "text": "we should deploy on friday"},
            ],
        },
        "qa": [
            {"question": "cache ttl?", "answer": "30s",
             "evidence": ["D1:1"], "category": 1},
            {"question": "adversarial?", "answer": "",
             "evidence": ["D1:2"], "category": 5},
            {"question": "no evidence?", "answer": "?",
             "evidence": [], "category": 2},
        ],
    }]
    report = locomo.evaluate(dataset, home_root=tmp_path)
    assert report["totals"] == {
        "conversations": 1,
        "turns": 2,
        "evaluated_questions": 1,
        "excluded_category_5": 1,
        "excluded_no_evidence": 1,
        "missing_evidence_refs": 0,
    }
    assert report["overall"]["n"] == 1
    assert report["by_category"]["1"]["n"] == 1


def test_report_records_embedder_and_progress(tmp_path, capsys):
    dataset = [{
        "sample_id": "synthetic",
        "conversation": {
            "session_1_date_time": "1:00 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Ada", "dia_id": "D1:1",
                 "text": "the cache ttl is thirty seconds"},
            ],
        },
        "qa": [{"question": "cache ttl?", "answer": "30s",
                "evidence": ["D1:1"], "category": 1}],
    }]
    report = locomo.evaluate(dataset, home_root=tmp_path, progress_every=1)
    assert report["embedder"] == "hashing-v1"
    err = capsys.readouterr().err
    assert "[locomo] conversations=1/1" in err


def test_no_progress_by_default(tmp_path, capsys):
    dataset = [{
        "sample_id": "synthetic",
        "conversation": {
            "session_1_date_time": "1:00 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Ada", "dia_id": "D1:1",
                 "text": "the cache ttl is thirty seconds"},
            ],
        },
        "qa": [{"question": "cache ttl?", "answer": "30s",
                "evidence": ["D1:1"], "category": 1}],
    }]
    locomo.evaluate(dataset, home_root=tmp_path)
    assert "[locomo]" not in capsys.readouterr().err
