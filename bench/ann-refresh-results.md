# ANN refresh — hnswlib vs USearch vs sqlite-vec @100k (loop tick 14)

- host: Intel64 Family 6 Model 183 Stepping 1, GenuineIntel / python 3.14.4 / numpy 2.5.4
- dataset: bench/baseline.make_dataset (clustered synthetic cosine, seed 7); 100 queries (seed 99); exact brute-force ground truth
- hnswlib arm: M=16, efC=200, ef=128 (the shipped configuration)
- usearch arm: connectivity=16, expansion_search=128, metric=cos
- sqlite-vec arm: vec0 exact scan (no ANN index exists in sqlite-vec); recall@10 == 1.000 by construction -- its p50 is the price of exactness

| dim | n | arm | build s | recall@10 | p50 ms | p95 ms |
|---:|---:|---|---:|---:|---:|---:|
| 384 | 100000 | hnswlib | 4.79 | 0.378 | 0.519 | 1.032 |
| 384 | 100000 | usearch | 10.38 | 0.32 | 1.124 | 1.791 |
| 384 | 100000 | sqlite-vec (exact scan) | 2.1 | 1.0 | 25.849 | 29.133 |
| 768 | 100000 | hnswlib | 11.45 | 0.285 | 0.907 | 1.257 |
| 768 | 100000 | usearch | 25.73 | 0.242 | 1.547 | 2.577 |
| 768 | 100000 | sqlite-vec (exact scan) | 4.93 | 1.0 | 71.993 | 82.674 |

Machine-readable: `ann-refresh-results.json` beside this file. `bench/baseline.py` remains the gated regression harness; this is the landscape record, not a gate.

## Verdict (2026-12-11, this machine)

- **Stay on hnswlib.** At matched graph/search settings USearch is worse on
  every axis measured here: recall@10 lower by ~0.04–0.06, p50 ~2x slower,
  build ~2x slower. (USearch's quantized/mobile builds are a different
  product; as a drop-in f32 HNSW it does not beat the shipped arm.)
- **sqlite-vec is not an ANN alternative** — it has no approximate index;
  its vec0 scan is exact (recall 1.000 by construction) at 25.8 ms (384-d) /
  72.0 ms (768-d) p50 per query over 100k rows, i.e. 50–80x the hnswlib p50.
  That gap is the measured value of OmniDB's sidecar design. The numbers
  also explain why baseline.py's SQ8-shortlist+rerank arm (0.881–0.896
  recall@10) exists: it buys most of exactness at ANN latency, which
  neither competitor arm here matches.
