"""LoCoMo turn-retrieval smoke evaluation for OmniDB.

This harness answers a narrower question than LoCoMo's full QA benchmark:
given every dialogue turn in a conversation, does recall rank the labelled
evidence turns highly for each non-adversarial question? It does not generate
answers and must not be reported as LoCoMo QA accuracy.

Protocol
--------
* Dataset: upstream ``snap-research/locomo`` ``data/locomo10.json`` (CC-BY-NC;
  keep the data local to this module's runs and do not redistribute it here).
* Unit of memory: one dialogue turn. Content is ``"Speaker: text"`` so the
  speaker remains searchable; metadata retains sample/session/turn ids, the
  session date string, and the parsed session timestamp.
* Questions: categories 1-4 with non-empty evidence. Category 5 is excluded
  because it is adversarial/no-answer by construction; the number excluded is
  reported rather than hidden.
* Retrieval: ``store.recall(question, k=10)`` per conversation. Recall uses
  the store's configured embedder (the default quick path is the hashing
  embedder; set OMNIDB_EMBEDDER=fastembed for the semantic path).
* Metrics are turn-level evidence hit@1/5/10, recall@5/10 (fraction of the
  labelled evidence turns found), and MRR over the first evidence hit.

The script accepts either a direct path or a URL (it downloads to a local
temp file only when given a URL), writes a JSON summary if requested, and
prints a compact table. It intentionally does not copy the dataset into the
repository.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path

# Allow `python bench/locomo_retrieval.py` from the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from omnidb_server.config import Config  # noqa: E402

SESSION_RE = re.compile(r"^session_(\d+)$")


def _parse_session_ms(value: str | None) -> int | None:
    if not value:
        return None
    text = value.strip()
    for fmt in (
        "%I:%M %p on %d %B, %Y",
        "%I:%M:%S %p on %d %B, %Y",
        "%d %B, %Y",
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return int(datetime.strptime(text, fmt).timestamp() * 1000)
        except ValueError:
            continue
    return None


def _load_dataset(source: str) -> list[dict]:
    if source.startswith(("http://", "https://")):
        with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as fh:
            with urllib.request.urlopen(source, timeout=120) as resp:  # noqa: S310 - explicit CLI input
                fh.write(resp.read())
            path = Path(fh.name)
    else:
        path = Path(source)
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("LoCoMo dataset must be a JSON list")
    return data


def _metrics_for_ranks(ranks: list[int], ks: tuple[int, ...] = (1, 5, 10)) -> dict:
    """Summarise first-evidence ranks.

    ``ranks`` contains the 1-based rank of the first retrieved evidence turn,
    or ``0`` when no evidence turn appears in the largest evaluated cut.
    Recall@k needs the full evidence-set overlap, so callers add that with
    ``_recall_at_k`` rather than deriving it from first-hit ranks alone.
    """
    if not ranks:
        return {"n": 0, "mrr": 0.0, **{f"hit@{k}": 0.0 for k in ks}}
    out = {"n": len(ranks)}
    for k in ks:
        out[f"hit@{k}"] = round(sum(1 for r in ranks if 0 < r <= k) / len(ranks), 4)
    out["mrr"] = round(sum((1.0 / r) if r else 0.0 for r in ranks) / len(ranks), 4)
    return out


def _recall_at_k(retrieved: list[object], evidence: set[object], k: int) -> float:
    if not evidence:
        return 0.0
    return len(set(retrieved[:k]) & evidence) / len(evidence)


def evaluate(
    dataset: list[dict],
    *,
    top_k: int = 10,
    max_conversations: int | None = None,
    home_root: Path | None = None,
    progress_every: int = 0,
) -> dict:
    """Run the turn-retrieval protocol and return a JSON-serialisable report."""
    if top_k < 10:
        raise ValueError("top_k must be at least 10 for the reported hit@10/recall@10")
    started = time.perf_counter()
    clean_home_parent = home_root is None
    tmp = tempfile.TemporaryDirectory(prefix="omnidb-locomo-") if clean_home_parent else None
    root = Path(home_root) if home_root is not None else Path(tmp.name)  # type: ignore[union-attr]
    root.mkdir(parents=True, exist_ok=True)

    per_category_ranks: dict[str, list[int]] = defaultdict(list)
    per_category_recall5: dict[str, list[float]] = defaultdict(list)
    per_category_recall10: dict[str, list[float]] = defaultdict(list)
    conversations: list[dict] = []
    total_turns = 0
    excluded_adversarial = 0
    excluded_no_evidence = 0
    missing_evidence_refs = 0
    embedder_name: str | None = None

    records = dataset if max_conversations is None else dataset[:max_conversations]
    try:
        for ci, record in enumerate(records):
            sample_id = str(record.get("sample_id") or f"conversation-{ci}")
            conversation = record.get("conversation") or {}
            home = root / f"conv-{ci}-{re.sub(r'[^A-Za-z0-9_.-]+', '-', sample_id)}"
            cfg = Config.load(home)
            # Segment by session inside one store, mirroring a chat memory
            # home; recall is asked only within this conversation's store.
            from omnidb_server.server import open_owned_store

            with open_owned_store(cfg) as store:
                if embedder_name is None:
                    embedder_name = store.embedder.name
                dia_to_memory: dict[str, int] = {}
                conv_turns = 0
                session_items = []
                for key, value in conversation.items():
                    match = SESSION_RE.match(key)
                    if match and isinstance(value, list):
                        session_items.append((int(match.group(1)), key, value))
                for session_no, session_key, turns in sorted(session_items):
                    date_text = conversation.get(f"{session_key}_date_time")
                    created_ms = _parse_session_ms(date_text if isinstance(date_text, str) else None)
                    for turn in turns:
                        if not isinstance(turn, dict):
                            continue
                        dia_id = turn.get("dia_id")
                        text = str(turn.get("text") or "").strip()
                        speaker = str(turn.get("speaker") or "")
                        if not text:
                            continue
                        content = f"{speaker}: {text}" if speaker else text
                        metadata = {
                            "source": "locomo10",
                            "sample_id": sample_id,
                            "session": session_key,
                            "session_number": session_no,
                            "dia_id": dia_id,
                            "speaker": speaker,
                            "session_date_time": date_text,
                        }
                        if isinstance(turn.get("img_url"), (str, list)):
                            metadata["img_url"] = turn.get("img_url")
                        row = store.remember_many(
                            [
                                {
                                    "content": content,
                                    "kind": "episodic",
                                    "metadata": metadata,
                                    **({"created_ms": created_ms} if created_ms is not None else {}),
                                }
                            ]
                        )[0]
                        if dia_id is not None:
                            dia_to_memory[str(dia_id)] = int(row["id"])
                        conv_turns += 1
                store.flush()
                total_turns += conv_turns

                evaluated = 0
                ranks: list[int] = []
                recall5: list[float] = []
                recall10: list[float] = []
                for qa in record.get("qa") or []:
                    if not isinstance(qa, dict):
                        continue
                    category = qa.get("category")
                    if category == 5:
                        excluded_adversarial += 1
                        continue
                    evidence_dias = [str(x) for x in (qa.get("evidence") or [])]
                    if not evidence_dias:
                        excluded_no_evidence += 1
                        continue
                    evidence_ids = {dia_to_memory[d] for d in evidence_dias if d in dia_to_memory}
                    missing_evidence_refs += len(evidence_dias) - len(evidence_ids)
                    if not evidence_ids:
                        continue
                    question = str(qa.get("question") or "").strip()
                    if not question:
                        continue
                    hits = store.recall(question, k=top_k)
                    retrieved_ids = [int(h["id"]) for h in hits]
                    first_rank = next((i + 1 for i, mid in enumerate(retrieved_ids) if mid in evidence_ids), 0)
                    ranks.append(first_rank)
                    recall5.append(_recall_at_k(retrieved_ids, evidence_ids, 5))
                    recall10.append(_recall_at_k(retrieved_ids, evidence_ids, 10))
                    cat = str(category)
                    per_category_ranks[cat].append(first_rank)
                    per_category_recall5[cat].append(recall5[-1])
                    per_category_recall10[cat].append(recall10[-1])
                    evaluated += 1
                conversations.append(
                    {
                        "sample_id": sample_id,
                        "turns": conv_turns,
                        "evaluated_questions": evaluated,
                        **_metrics_for_ranks(ranks),
                        "recall@5": round(sum(recall5) / len(recall5), 4) if recall5 else 0.0,
                        "recall@10": round(sum(recall10) / len(recall10), 4) if recall10 else 0.0,
                    }
                )
            if progress_every > 0 and (ci + 1) % progress_every == 0:
                print(
                    f"[locomo] conversations={ci + 1}/{len(records)} "
                    f"turns={total_turns} elapsed_s={time.perf_counter() - started:.1f}",
                    file=sys.stderr,
                    flush=True,
                )
    finally:
        if tmp is not None:
            # Windows can keep SQLite/WAL handles briefly after close; temp
            # cleanup must not discard an otherwise complete evaluation.
            try:
                tmp.cleanup()
            except PermissionError:
                pass

    all_ranks = [r for ranks in per_category_ranks.values() for r in ranks]
    all_recall5 = [r for values in per_category_recall5.values() for r in values]
    all_recall10 = [r for values in per_category_recall10.values() for r in values]
    categories: dict[str, dict] = {}
    for cat in sorted(per_category_ranks):
        categories[cat] = {
            **_metrics_for_ranks(per_category_ranks[cat]),
            "recall@5": round(sum(per_category_recall5[cat]) / len(per_category_recall5[cat]), 4)
            if per_category_recall5[cat]
            else 0.0,
            "recall@10": round(sum(per_category_recall10[cat]) / len(per_category_recall10[cat]), 4)
            if per_category_recall10[cat]
            else 0.0,
        }
    overall = {
        **_metrics_for_ranks(all_ranks),
        "recall@5": round(sum(all_recall5) / len(all_recall5), 4) if all_recall5 else 0.0,
        "recall@10": round(sum(all_recall10) / len(all_recall10), 4) if all_recall10 else 0.0,
    }
    return {
        "benchmark": "LoCoMo10 turn-level evidence retrieval (smoke protocol)",
        "not_qa_accuracy": True,
        "dataset_source": "snap-research/locomo data/locomo10.json (CC-BY-NC-4.0)",
        "embedder": embedder_name,
        "embedder_note": (
            "Uses the store config resolved in this environment; report the embedder with any published numbers."
        ),
        "conversations": conversations,
        "totals": {
            "conversations": len(conversations),
            "turns": total_turns,
            "evaluated_questions": overall["n"],
            "excluded_category_5": excluded_adversarial,
            "excluded_no_evidence": excluded_no_evidence,
            "missing_evidence_refs": missing_evidence_refs,
        },
        "overall": overall,
        "by_category": categories,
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
    parser.add_argument("--dataset", required=True, help="path to locomo10.json or an https URL")
    parser.add_argument("--out", help="write the JSON report to this path")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--max-conversations", type=int)
    parser.add_argument("--home-root", help="directory for per-conversation homes")
    parser.add_argument("--progress-every", type=int, default=0, help="print progress to stderr every N conversations")
    args = parser.parse_args(argv)

    try:
        dataset = _load_dataset(args.dataset)
    except FileNotFoundError:
        return _fail(f"dataset not found: {args.dataset}")
    except IsADirectoryError:
        return _fail(f"dataset path is a directory: {args.dataset}")
    except PermissionError as exc:
        return _fail(f"cannot read dataset {args.dataset}: {exc}")
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return _fail(f"dataset is not valid JSON ({args.dataset}): {exc}")
    except ValueError as exc:  # not-a-list shape refusal from _load_dataset
        return _fail(f"invalid dataset ({args.dataset}): {exc}")
    except OSError as exc:  # URL fetch failures (URLError subclasses OSError)
        return _fail(f"cannot load dataset {args.dataset}: {exc}")

    try:
        report = evaluate(
            dataset,
            top_k=args.top_k,
            max_conversations=args.max_conversations,
            home_root=Path(args.home_root) if args.home_root else None,
            progress_every=args.progress_every,
        )
    except ValueError as exc:  # top_k guard
        return _fail(str(exc))
    except Exception as exc:  # store/config/embedder faults (typed taxonomy)
        from omnidb_server.config import ConfigError
        from omnidb_server.db import DbError
        from omnidb_server.embeddings import EmbeddingError
        from omnidb_server.store import StoreError
        from omnidb_server.vector_index import VectorIndexError

        if not isinstance(exc, (StoreError, DbError, EmbeddingError, VectorIndexError, ConfigError, OSError)):
            raise
        return _fail(str(exc))

    if args.out:
        try:
            Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
        except OSError as exc:
            return _fail(f"cannot write report to {args.out}: {exc}")
    print("LoCoMo turn-retrieval smoke (NOT QA accuracy)")
    print(
        json.dumps(
            {
                "totals": report["totals"],
                "overall": report["overall"],
                "by_category": report["by_category"],
                "took_s": report["took_s"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
