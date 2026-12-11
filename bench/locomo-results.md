# LoCoMo retrieval smoke results

## What this is — and is not

This is a **turn-level evidence-retrieval smoke run**, not LoCoMo QA accuracy.
No answer generation or LLM judging was performed. It measures whether
OmniDB's `recall` ranks LoCoMo's labelled evidence dialogue turns near the
top for each question.

Reproduce with:

```bash
python bench/locomo_retrieval.py --dataset <path-to-locomo10.json> \
  --out bench/locomo-retrieval-results.json
```

The dataset is upstream `snap-research/locomo` `data/locomo10.json`, licensed
CC-BY-NC-4.0. It is intentionally **not vendored** in this repository; fetch
it locally and pass its path. The machine-readable output of the run below is
committed as `bench/locomo-retrieval-results.json`.

## Protocol

- One fresh OmniDB store per conversation (10 conversations, 5,882 turns).
- One memory per dialogue turn, content `"Speaker: text"`, with
  sample/session/`dia_id`/speaker/date metadata and the parsed session date
  as `created_ms`.
- Questions: categories 1–4 with resolvable evidence (1,531 evaluated).
  Category 5 (adversarial, 446) and rows with no evidence field (4) are
  excluded and counted. Ten evidence references point at turns absent from
  the payload; questions whose evidence all vanished that way are skipped by
  the harness and the missing-reference count is reported.
- Retrieval: `store.recall(question, k=10)` using the environment's resolved
  embedder. The run committed here used the default `hashing` embedder
  (offline, lexical-ish), so treat the absolute numbers as a floor for the
  plumbing, not as a semantic-embedding result. Re-run with
  `OMNIDB_EMBEDDER=fastembed` for the semantic path (model download on first
  use).

## Results (hashing embedder, 2026-12-11)

| slice | n | hit@1 | hit@5 | hit@10 | recall@5 | recall@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|---:|
| overall | 1,531 | 0.0189 | 0.1006 | 0.2129 | 0.0779 | 0.1726 | 0.0601 |
| cat 1 (multi-hop) | 281 | 0.0391 | 0.1637 | 0.3203 | 0.0587 | 0.1378 | 0.1010 |
| cat 2 (temporal) | 320 | 0.0250 | 0.1375 | 0.2625 | 0.1359 | 0.2536 | 0.0779 |
| cat 3 (open-domain) | 89 | 0.0000 | 0.0787 | 0.1685 | 0.0431 | 0.1111 | 0.0374 |
| cat 4 (single-hop) | 841 | 0.0119 | 0.0678 | 0.1629 | 0.0660 | 0.1599 | 0.0421 |

Runtime: 4.35 s end-to-end on this machine (ingest + 1,531 recalls).

## Semantic rerun (fastembed / bge-small, loop tick 16)

Same protocol, `OMNIDB_EMBEDDER=fastembed` (default model
`BAAI/bge-small-en-v1.5`); machine-readable run in
`locomo-retrieval-fastembed-results.json`. Runtime 239 s.

| slice | n | hit@1 | hit@5 | hit@10 | recall@10 | MRR |
|---|---:|---:|---:|---:|---:|---:|
| overall | 1,531 | 0.0176 | 0.0993 | 0.3063 | 0.2517 | 0.0687 |
| cat 1 (multi-hop) | 281 | 0.0463 | 0.2064 | 0.4520 | 0.2264 | 0.1274 |
| cat 2 (temporal) | 320 | 0.0250 | 0.1437 | 0.3844 | 0.3654 | 0.0960 |
| cat 3 (open-domain) | 89 | 0.0112 | 0.1348 | 0.3483 | 0.2626 | 0.0781 |
| cat 4 (single-hop) | 841 | 0.0059 | 0.0428 | 0.2235 | 0.2158 | 0.0377 |

Reading: semantics help where the question must be *understood* rather than
matched — cat 1 hit@10 0.3203→0.4520, cat 3 (open-domain) 0.1685→0.3483,
overall hit@10 0.2129→0.3063. But the largest slice, cat 4 single-hop,
regresses at small k (hit@5 0.0678→0.0428): paraphrased single-hop questions
share surface tokens with their evidence turns, and the dense leg's top
ranks crowd out the FTS hits that hashing relied on. That is a fusion
weighting observation (dense 0.7 / sparse 0.3), recorded here rather than
tuned against this benchmark — tuning weights on the test set would
invalidate the comparison.

## Honest reading

- The plumbing works end-to-end at benchmark shape: 5,882 turns ingested,
  evidence ids resolved back to memory ids, per-category metrics computed.
- The absolute retrieval quality with the hashing embedder is low — expected:
  hashing vectors carry almost no semantics, so this mostly exercises the
  FTS leg plus exact-token overlap. Single-hop (cat 4) is paradoxically the
  weakest slice, consistent with paraphrased questions whose evidence turns
  share few surface tokens.
- The meaningful follow-up is the same command under `fastembed`; until that
  run is recorded, no semantic-quality claim is made from these numbers.
- LongMemEval was **not** run in this tick: its S split is a 277 MB download
  and its headline metric is QA accuracy under a reader LLM, which this
  harness does not do. The retrieval-only protocol above (evidence-session
  hit rates) is the honest next step there, not a number invented here.
