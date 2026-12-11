# LongMemEval-S retrieval results

## What this is — and is not

**Session-level evidence retrieval**, not LongMemEval QA accuracy. The
benchmark's headline metric grades a reader LLM's answers; OmniDB is the
memory server underneath, so the honest number here is the retrieval recall
upstream itself defines (against `answer_session_ids`), with abstention
instances skipped exactly as upstream's retrieval evaluator skips them.

Reproduce with:

```bash
python bench/longmemeval_retrieval.py \
  --dataset <path-to-longmemeval_s_cleaned.json> \
  --out bench/longmemeval-retrieval-results.json
```

Dataset: `xiaowu0162/longmemeval-cleaned` `longmemeval_s_cleaned.json`
(500 instances, 277 MB — streamed record-by-record; never vendored here).

## Protocol

- One fresh store per instance; one memory per haystack **session**
  (22,407 sessions ingested), content = turns joined as `"role: content"`,
  metadata carrying `session_id`/date/turn-count, `created_ms` = session
  timestamp.
- 470 evaluated; 30 abstention (`*_abs`) skipped and counted; 0 skipped for
  missing evidence.
- `store.recall(question, k=10)` mapped back to session ids, under the
  default **hashing** embedder (offline floor, same caveat as the LoCoMo
  smoke). Re-run with `OMNIDB_EMBEDDER=fastembed` for the semantic path.

## Results (hashing embedder, 2026-12-11, 214 s end-to-end)

| slice | n | hit@1 | hit@5 | hit@10 | recall@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| overall | 470 | 0.2660 | 0.5468 | 0.7404 | 0.5794 | 0.3911 |
| knowledge-update | 72 | 0.2639 | 0.5972 | 0.8056 | 0.6111 | 0.3994 |
| multi-session | 121 | 0.2645 | 0.5702 | 0.8430 | 0.5523 | 0.4073 |
| single-session-assistant | 56 | 0.5893 | 0.7679 | 0.8571 | 0.8571 | 0.6736 |
| single-session-preference | 30 | 0.0333 | 0.1667 | 0.2333 | 0.2333 | 0.0842 |
| single-session-user | 64 | 0.1406 | 0.3906 | 0.6250 | 0.6250 | 0.2579 |
| temporal-reasoning | 127 | 0.2441 | 0.5669 | 0.7323 | 0.5235 | 0.3858 |

## Semantic rerun (fastembed / bge-small, loop tick 16b)

Same protocol, `OMNIDB_EMBEDDER=fastembed` (default model
`BAAI/bge-small-en-v1.5`); machine-readable run in
`longmemeval-retrieval-fastembed-results.json`. Totals are identical to the
hashing run (470 evaluated, 22,407 sessions, 30 abstention skipped), so the
comparison is apples-to-apples. Runtime 8,709 s CPU end-to-end (the harness
opens one store per instance; the per-process model-reuse cache from tick 17
does not retroactively speed this run).

| slice | n | hit@1 | hit@5 | hit@10 | recall@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| overall | 470 | 0.8234 | 0.9660 | 0.9766 | 0.9592 | 0.8861 |
| knowledge-update | 72 | 0.9028 | 1.0000 | 1.0000 | 0.9861 | 0.9514 |
| multi-session | 121 | 0.8678 | 0.9917 | 0.9917 | 0.9552 | 0.9147 |
| single-session-assistant | 56 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| single-session-preference | 30 | 0.6333 | 0.9000 | 0.9333 | 0.9333 | 0.7331 |
| single-session-user | 64 | 0.6719 | 0.9375 | 0.9688 | 0.9688 | 0.7904 |
| temporal-reasoning | 127 | 0.7795 | 0.9370 | 0.9528 | 0.9311 | 0.8561 |

Reading: at session granularity the semantic path is decisive — overall
hit@10 0.7404→0.9766 and MRR 0.3911→0.8861. The slice the hashing run
flagged as weakest, **single-session-preference**, moves most:
hit@10 0.2333→0.9333, exactly as predicted (taste demonstrated across a
whole session, little surface overlap with the question). Unlike the
turn-level LoCoMo rerun (tick 16a), no slice regresses at session
granularity: sessions are long documents, and dense semantics over them
does not crowd out the FTS hits the way it did for short single-hop turns.

## Honest reading

- Session-level retrieval plumbing works at full benchmark shape:
  22,407 sessions ingested across 470 independent hometowns, evidence
  sessions ranked in the top-10 for ~74% of questions under the *weakest*
  (hashing) embedder, where the FTS leg does most of the work.
- The weak slice under hashing was real and informative:
  **single-session-preference** (hit@10 0.2333). Those questions ask what
  the user tends to prefer; the evidence is a whole session demonstrating
  a taste, with little surface-token overlap to the question — exactly
  where lexical retrieval is weakest. The fastembed rerun confirms it:
  that slice gains the most (+0.7000 hit@10).
- Multi-session *recall* (0.5523) trails its *hit* rate (0.8430) as
  expected: finding one of several evidence sessions is easier than finding
  them all in the top-10.
- No QA-accuracy claim is made from these numbers. A reader-LLM grading run
  is a separate, costlier protocol.
