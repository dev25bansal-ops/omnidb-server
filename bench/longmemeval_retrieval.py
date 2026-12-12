"""LongMemEval-S session-retrieval smoke evaluation for OmniDB.

Narrower than the benchmark's headline metric by design: this measures
*retrieval*, not QA. Upstream LongMemEval scores a reader LLM's answers
(GPT-4o auto-evaluation); OmniDB is a server, not a reader, so the honest
claim available here is the one upstream itself defines for retrieval:
session-level memory recall accuracy against ``answer_session_ids``.

Protocol
--------
* Dataset: ``longmemeval_s_cleaned.json`` from
  ``xiaowu0162/longmemeval-cleaned`` on Hugging Face (500 instances; keep
  local, do not vendor). One fresh store per instance.
* Unit of memory: one haystack **session** (the benchmark's own retrieval
  granularity option), content = the session's turns joined as
  ``"role: content"`` lines, metadata carrying ``session_id``, the session
  date, and the turn count. ``created_ms`` = the session timestamp.
* Questions: all non-abstention instances (``*_abs`` ids are skipped and
  counted, exactly as upstream's retrieval evaluator skips them: there is no
  evidence location to retrieve).
* Retrieval: ``store.recall(question, k=10)`` mapped back to session ids.
* Metrics: session-level hit@1/5/10 (any answer session in the top-k),
  recall@5/10 (fraction of answer sessions found), and MRR over the first
  answer-session hit. Reported overall and by ``question_type``.

Run with the hashing embedder for the offline floor, or
``OMNIDB_EMBEDDER=fastembed`` for the semantic path.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

# Allow `python bench/longmemeval_retrieval.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omnidb_server.config import Config  # noqa: E402


def _parse_ts_ms(value) -> int | None:
    """Parse an ISO-ish haystack timestamp ('2023/05/20 (Sat) 02:21' or ISO)."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    for fmt in (
        "%Y/%m/%d (%a) %H:%M",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y/%m/%d (%a) %H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            dt = datetime.strptime(text, fmt).replace(tzinfo=timezone.utc)
            return int(dt.timestamp() * 1000)
        except ValueError:
            continue
    return None


def _take(iterable, n: int):
    for i, item in enumerate(iterable):
        if i >= n:
            break
        yield item


def iter_dataset(path: str | Path):
    """Stream top-level records from the dataset JSON array, one at a time.

    The S split is 277MB on disk and materialising all 500 instances at once
    blows past comfortable memory in the reference decoder (observed
    MemoryError on a 32GB machine). The protocol only ever needs one
    instance in memory (one store at a time), so stream them.
    """
    text = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    i = text.index("[") + 1
    n = len(text)
    while i < n:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n or text[i] == "]":
            break
        record, j = decoder.raw_decode(text, i)
        yield record
        i = j


def _session_text(turns: list) -> str:
    lines = []
    for turn in turns:
        if isinstance(turn, dict):
            role = str(turn.get("role") or "")
            content = str(turn.get("content") or "").strip()
            if content:
                lines.append(f"{role}: {content}" if role else content)
    return "\n".join(lines)


def _metrics(ranks: list[int], recalls5: list[float], recalls10: list[float]) -> dict:
    n = len(ranks)
    if n == 0:
        return {"n": 0, "hit@1": 0.0, "hit@5": 0.0, "hit@10": 0.0, "recall@5": 0.0, "recall@10": 0.0, "mrr": 0.0}
    return {
        "n": n,
        "hit@1": round(sum(1 for r in ranks if 0 < r <= 1) / n, 4),
        "hit@5": round(sum(1 for r in ranks if 0 < r <= 5) / n, 4),
        "hit@10": round(sum(1 for r in ranks if 0 < r <= 10) / n, 4),
        "recall@5": round(sum(recalls5) / n, 4),
        "recall@10": round(sum(recalls10) / n, 4),
        "mrr": round(sum((1.0 / r) if r else 0.0 for r in ranks) / n, 4),
    }


def evaluate(
    dataset,
    *,
    top_k: int = 10,
    max_instances: int | None = None,
    home_root: Path | None = None,
    progress_every: int = 0,
) -> dict:
    """Run the session-retrieval protocol; returns a JSON-serialisable report.

    ``dataset`` is any iterable of instance records (a list is fine for tests;
    the CLI passes the `iter_dataset` stream so the 277MB file is never fully
    materialised).
    """
    if top_k < 10:
        raise ValueError("top_k must be at least 10 for hit@10/recall@10")
    started = time.perf_counter()
    tmp = None
    if home_root is None:
        tmp = tempfile.TemporaryDirectory(prefix="omnidb-longmemeval-")
        root = Path(tmp.name)
    else:
        root = Path(home_root)
    root.mkdir(parents=True, exist_ok=True)

    from omnidb_server.server import open_owned_store

    by_type_ranks: dict[str, list[int]] = defaultdict(list)
    by_type_r5: dict[str, list[float]] = defaultdict(list)
    by_type_r10: dict[str, list[float]] = defaultdict(list)
    instances: list[dict] = []
    total_sessions = 0
    skipped_abstention = 0
    skipped_no_evidence = 0
    embedder_name: str | None = None

    records_seen = 0
    records = dataset if max_instances is None else _take(dataset, max_instances)
    try:
        for ci, record in enumerate(records):
            records_seen = ci + 1
            qid = str(record.get("question_id") or f"instance-{ci}")
            if qid.endswith("_abs"):
                skipped_abstention += 1
                continue
            answer_sessions = {str(s) for s in (record.get("answer_session_ids") or [])}
            if not answer_sessions:
                skipped_no_evidence += 1
                continue
            session_ids = [str(s) for s in (record.get("haystack_session_ids") or [])]
            sessions = record.get("haystack_sessions") or []
            dates = record.get("haystack_dates") or []
            if len(sessions) != len(session_ids):
                skipped_no_evidence += 1
                continue

            safe = re.sub(r"[^A-Za-z0-9_.-]+", "-", qid)
            home = root / f"inst-{ci}-{safe}"
            cfg = Config.load(home)
            with open_owned_store(cfg) as store:
                if embedder_name is None:
                    embedder_name = store.embedder.name
                sid_to_memory: dict[str, int] = {}
                for i, (sid, turns) in enumerate(zip(session_ids, sessions)):
                    text = _session_text(turns if isinstance(turns, list) else [])
                    if not text:
                        continue
                    date_text = dates[i] if i < len(dates) else None
                    created_ms = _parse_ts_ms(date_text)
                    row = store.remember_many(
                        [
                            {
                                "content": text,
                                "kind": "episodic",
                                "metadata": {
                                    "source": "longmemeval_s",
                                    "question_id": qid,
                                    "session_id": sid,
                                    "session_date": date_text,
                                    "turn_count": len(turns) if isinstance(turns, list) else 0,
                                },
                                **({"created_ms": created_ms} if created_ms is not None else {}),
                            }
                        ]
                    )[0]
                    sid_to_memory[sid] = int(row["id"])
                store.flush()
                total_sessions += len(sid_to_memory)

                evidence_ids = {sid_to_memory[s] for s in answer_sessions if s in sid_to_memory}
                question = str(record.get("question") or "").strip()
                if not evidence_ids or not question:
                    continue
                hits = store.recall(question, k=top_k)
                retrieved = [int(h["id"]) for h in hits]
                rank = next((i + 1 for i, mid in enumerate(retrieved) if mid in evidence_ids), 0)
                r5 = len(set(retrieved[:5]) & evidence_ids) / len(evidence_ids)
                r10 = len(set(retrieved[:10]) & evidence_ids) / len(evidence_ids)
                qtype = str(record.get("question_type") or "unknown")
                by_type_ranks[qtype].append(rank)
                by_type_r5[qtype].append(r5)
                by_type_r10[qtype].append(r10)
                instances.append(
                    {"question_id": qid, "question_type": qtype, "sessions": len(sid_to_memory), "first_hit_rank": rank}
                )
            if progress_every > 0 and records_seen % progress_every == 0:
                print(
                    f"[longmemeval] records={records_seen} "
                    f"evaluated={len(instances)} sessions={total_sessions} "
                    f"elapsed_s={time.perf_counter() - started:.1f}",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if tmp is not None:
            try:
                tmp.cleanup()
            except PermissionError:
                pass  # Windows keeps handles briefly; temp is reclaimed by OS

    all_ranks = [r for v in by_type_ranks.values() for r in v]
    all_r5 = [r for v in by_type_r5.values() for r in v]
    all_r10 = [r for v in by_type_r10.values() for r in v]
    return {
        "benchmark": "LongMemEval-S session-level evidence retrieval (smoke protocol)",
        "not_qa_accuracy": True,
        "dataset_source": "xiaowu0162/longmemeval-cleaned longmemeval_s_cleaned.json",
        "embedder": embedder_name,
        "totals": {
            "instances": records_seen,
            "evaluated": len(all_ranks),
            "sessions_ingested": total_sessions,
            "skipped_abstention": skipped_abstention,
            "skipped_no_evidence": skipped_no_evidence,
        },
        "overall": _metrics(all_ranks, all_r5, all_r10),
        "by_type": {t: _metrics(by_type_ranks[t], by_type_r5[t], by_type_r10[t]) for t in sorted(by_type_ranks)},
        "instances": instances,
        "took_s": round(time.perf_counter() - started, 2),
    }


def _fail(message: str) -> int:
    """One-line operator refusal (tick 54): bench CLIs share cli.main's
    boundary contract — a bad dataset path, malformed JSON, an
    out-of-range --top-k, an unwritable --out or an unusable embedder
    is exit 2 with the fault named, never a traceback."""
    print(f"error: {message}", file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="path to longmemeval_s_cleaned.json")
    parser.add_argument("--out", help="write the JSON report to this path")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-instances", type=int)
    parser.add_argument("--home-root", help="directory for per-instance homes")
    parser.add_argument("--progress-every", type=int, default=0, help="print progress to stderr every N records")
    args = parser.parse_args(argv)

    # The dataset is a stream (277MB); faults surface lazily during
    # evaluate(), so the typed boundary wraps the whole run and
    # distinguishes dataset-shape faults (JSON errors, the missing
    # '[' substring guard) from store/config/embedder faults.
    try:
        report = evaluate(
            iter_dataset(args.dataset),
            top_k=args.top_k,
            max_instances=args.max_instances,
            home_root=Path(args.home_root) if args.home_root else None,
            progress_every=args.progress_every,
        )
    except FileNotFoundError:
        return _fail(f"dataset not found: {args.dataset}")
    except IsADirectoryError:
        return _fail(f"dataset path is a directory: {args.dataset}")
    except PermissionError as exc:
        return _fail(f"cannot read dataset {args.dataset}: {exc}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return _fail(f"dataset is not valid JSON ({args.dataset}): {exc}")
    except ValueError as exc:  # top_k guard; 'substring not found' = no '['
        if str(exc) == "substring not found":
            return _fail(f"dataset is not a JSON array ({args.dataset})")
        return _fail(str(exc))
    except Exception as exc:  # store/config/embedder faults (typed taxonomy)
        from omnidb_server.config import ConfigError
        from omnidb_server.db import DbError
        from omnidb_server.embeddings import EmbeddingError
        from omnidb_server.store import StoreError
        from omnidb_server.vector_index import VectorIndexError

        if not isinstance(exc, (StoreError, DbError, EmbeddingError, VectorIndexError, ConfigError, OSError)):
            raise
        return _fail(str(exc) or repr(exc))

    if args.out:
        try:
            Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        except OSError as exc:
            return _fail(f"cannot write report to {args.out}: {exc}")
    print("LongMemEval-S session-retrieval smoke (NOT QA accuracy)")
    print(
        json.dumps(
            {
                "totals": report["totals"],
                "overall": report["overall"],
                "by_type": report["by_type"],
                "took_s": report["took_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
