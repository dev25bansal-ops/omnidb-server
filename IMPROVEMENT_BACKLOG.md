# OmniDB vs Tier 1 / Tier 2 — improvement backlog

Derived from COMPETITIVE_LANDSCAPE.md (2026-12-11). Each item is sized so
one 5-minute loop tick can ship it (or start it). Ordered by
impact-per-effort. Check items off as they land; note the commit.

## P0 — discoverability (why Tier-2 projects with 13–261★ win today)

- [x] Repo description + topics on GitHub (description was empty, topics [])
- [x] Fix placeholder Documentation URL in pyproject.toml
      (`github.com/yourname/omnidb-server` → real repo)
- [x] README: comparison table vs Mem0/Zep/memory-graph/Mnemosyne
      (one screen, honest, with sources) — the landscape doc distilled
- [ ] README: MCP Registry / awesome-mcp listings (submit PRs) — blocked on
      interactive GitHub/OAuth auth; do alongside the `mcp-publisher` publish
- [x] Add `server.json` for the MCP Registry if the schema is public — schema
      is public (2025-12-11); file validated against the live schema. Publish
      step still needs the user's GitHub login AND a PyPI re-release carrying
      the `mcp-name:` README token (ownership verification reads the live
      PyPI description, which as of this tick lacks the token)

## P1 — Tier-2 feature parity gaps

- [x] Typed edge labels beyond strings? (memory-graph: SOLVES/CAUSES/…)
      — OmniDB already stores labels; add named presets + docs, not schema
- [x] Temporal/as-of queries (memory-graph, Zep): `related(as_of=ms)`,
      `query({as_of})` filtering on created_ms / validity window
- [x] Session briefing command (`briefing`): top recent memories by kind
      for an agent waking up cold — CLI + MCP tool
- [x] Entity extraction on remember (Mem0): surface named entities into
      metadata so recall can match on them; offline-safe default
- [x] Export/import between backends parity note (already indexed)

## P2 — Tier-1 differentiators worth stealing

- [x] Mem0-style ADD-only extraction mode in consolidation (append facts,
      never delete) — already the design intent; document + test the contract
- [x] Temporal reasoning in recall scoring: boost rows whose metadata
      timestamps are "current" for present-tense queries (needs a signal)
- [x] Dashboard-free ops: `doctor` already exists; add `omnidb-server
      briefing` + richer `stats` (P1 covers briefing)
- [x] Hosted-mode hardening: rate limiting + request-size caps on
      serve-http (check current state first — may already exist)

## P3 — scale/eval credibility

- [x] Publish LoCoMo numbers via the bench harness — turn-level evidence
      retrieval smoke (NOT QA accuracy) in bench/locomo-results.md;
      hashing-embedder floor recorded, fastembed follow-up remains below
- [x] LongMemEval retrieval numbers (evidence-session hit rates; QA accuracy
      needs a reader LLM and is out of scope for the harness) — done tick 15:
      session-level hit@10 0.7404 / recall@10 0.5794 / MRR 0.3911 over 470
      instances (hashing floor); preference slice honestly weakest (0.2333)
- [x] ANN benchmark refresh: hnswlib vs USearch vs sqlite-vec at 100k+
      (bench/baseline.py extension) — bench/ann_refresh.py @100k×{384,768}:
      usearch trails hnswlib on recall and latency at matched settings;
      sqlite-vec exact scan costs 26–72ms/query (50–80x hnswlib p50).
      Verdict: stay on hnswlib; no backend switch warranted.
- [x] PyPI publish checklist (0.1.3 in repo; upstream verified 2026-12-11 =
      0.1.2) — docs/pypi-release-checklist.md: clean build + twine check +
      wheel inspection (entry point, URLs, mcp-name token) + clean-venv
      install all verified; only the maintainer's `twine upload` remains

## Done log

- 2026-12-11 — P0 discoverability batch (loop tick 1): GitHub description +
  homepage + 10 topics set live; pyproject URLs fixed (real owner, +
  Repository/Issues); README gained the "How it compares" table linking
  COMPETITIVE_LANDSCAPE.md. Committed with this log update.
- 2026-12-11 — P1 temporal fence (loop tick 2): `as_of` (epoch ms) on
  `recall`/`query`/`related` (store, MCP tools, CLI `--as-of`), fenced into
  every SQL leg, the dense-candidate filter, the graph both-endpoints join,
  and the related() walk (no traversal *through* future nodes). 6 new tests
  in tests/test_as_of_temporal.py; full suite 858 passed.
- 2026-12-11 — P1 session briefing (loop tick 3): `briefing()` store method
  (recent overall + per-kind + most-accessed, tenant-fenced, fixed-shape SQL
  per SEC-A3-10), MCP `briefing` tool (12th tool; surface test updated), CLI
  `briefing` (read-only path). 7 new tests in tests/test_briefing.py; full
  suite 865 passed.
- 2026-12-11 — P1 entity extraction (loop tick 4): offline, deterministic
  `entities.py` (URLs > camelCase > proper-noun spans; case-insensitive
  dedupe, cap 32) attached by `remember_many` as `metadata["entities"]`
  (caller-supplied wins; `extract_entities=False` / `OMNIDB_EXTRACT_ENTITIES`
  disables). `filter_metadata` gained membership semantics for list-valued
  keys so `{"entities": "<name>"}` actually matches. 9 new tests; full suite
  874 passed.
- 2026-12-11 — P0 MCP Registry metadata (loop tick 5): `server.json` added
  (name `io.github.dev25bansal-ops/omnidb-server`, pypi package `0.1.3`,
  runtimeHint `uvx`, stdio transport, `OMNIDB_HOME` env var), validated
  against the live 2025-12-11 schema (description 97/100 chars); README gained
  the `<!-- mcp-name: … -->` ownership token for the next PyPI release.
  Verified the PyPI package `omnidb-server` 0.1.3 genuinely exists upstream.
  — superseded at tick 13: live PyPI has no 0.1.3 (latest 0.1.2).
  Publishing itself needs the user's interactive GitHub login. Full suite
  874 passed.
- 2026-12-11 — P1 edge-label presets (loop tick 6): `labels.py` names the
  shared vocabulary (`related` default unchanged, plus supports/contradicts/
  causes/solves/depends_on/context/derived_from/supersedes/references);
  presets surface in `schema()` under `edge_label_presets` and in the
  `related` tool docstring. Advisory only — any string remains a legal label,
  no schema change. 5 new tests; full suite 879 passed.
- 2026-12-11 — P1 export/import parity note (loop tick 7): docs/
  export-import-parity.md states the roundtrip contract (ids/fields/edges/
  recall preserved; tombstones, vectors, last_accessed_ms, edge timestamps
  and per-record tenant deliberately dropped; backup is the lossless path).
  3 new tests pin the lossy corners; full suite 882 passed.
- 2026-12-11 — P2 ADD-only consolidation contract (loop tick 8): documented
  in docs/consolidation-contract.md; the dedup refresh now merges full
  provenance (`origin`/`confidence`/`source_episodes`) instead of confidence
  alone, so a directly-written row is tagged from its first refresh.
  3 new contract tests (never-delete, provenance merge, contradiction
  coexistence); full suite 885 passed.
- 2026-12-11 — P2 serve-http hardening (loop tick 9): audit found auth was
  fail-closed but there was no rate limiting or body-size cap. Added
  `http_guard.HttpGuard` (pure-ASGI): declared + streamed body cap → 413,
  per-tenant token bucket (identity resolved via the same registry as the
  token verifier) and per-IP bucket for unauthenticated traffic → 429 +
  Retry-After. `run_http` now serves the guarded app via uvicorn directly;
  knobs `http_max_body_bytes` (1 MiB), `http_rate_per_minute` (600),
  `http_ip_rate_per_minute` (120), 0 disables a limiter. 12 new tests;
  live smoke (authed 200 / anon 401) verified; full suite 897 passed.
- 2026-12-11 — P2 temporal reasoning in scoring (loop tick 10): the signal
  the backlog asked for turned out to be textual — `is_present_tense_query`
  (explicit now-words only, never bare tense) gates an additive freshness
  term (`temporal_weight`, default 0.10) in `run_recall`, exposed per-row as
  `temporal`. Exactly 0.0 for non-present queries and under corpus_mode.
  22 new tests; full suite 919 passed.
- 2026-12-11 — P2 dashboard-free ops stats (loop tick 11): `stats()` gained
  `total_rows`, `superseded`, and a tenant-fenced `activity` section
  (creation window, unconsolidated-episode backlog, entity-tagged rows,
  access totals). Existing keys unchanged; CLI prints the richer JSON as-is.
  4 new tests; full suite 923 passed.
- 2026-12-11 — P3 LoCoMo retrieval smoke (loop tick 12): added
  `bench/locomo_retrieval.py` (one store per conversation, one memory per
  turn, categories 1-4 with evidence; category 5/no-evidence excluded and
  counted). Full hashing-embedder run: 5,882 turns, 1,531 questions,
  hit@10 0.2129 / recall@10 0.1726 / MRR 0.0601 -- a plumbing floor, not QA
  accuracy and not a semantic claim. Results in bench/locomo-results.md +
  bench/locomo-retrieval-results.json; dataset itself not vendored (CC-BY-NC).
  7 harness tests; dataset-free suite unaffected.
- 2026-12-11 — P3 PyPI release checklist (loop tick 13): verified upstream
  PyPI latest is 0.1.2 (repo is 0.1.3 -- README install command is one
  release behind until upload). Clean-built wheel+sdist from the current
  tree: twine check PASSED both, entry point/URLs/mcp-name token correct,
  clean-venv install + CLI smoke OK. Checklist in
  docs/pypi-release-checklist.md; maintainer upload + mcp-publisher publish
  remain (need maintainer credentials/GitHub login).
- 2026-12-11 — P3 ANN landscape refresh (loop tick 14): bench/ann_refresh.py
  measures hnswlib (shipped) vs usearch.index vs sqlite-vec vec0 at
  100k×{384,768} on baseline.py's dataset/truth. USearch: recall@10
  0.320/0.242 vs hnswlib 0.378/0.285, ~2x slower p50 and build. sqlite-vec:
  exact (1.000) at 25.8/72.0ms p50 -- 50-80x hnswlib. Verdict recorded in
  bench/ann-refresh-results.md: stay on hnswlib. Full suite 930 passed.
- 2026-12-11 — P3 LongMemEval-S retrieval smoke (loop tick 15): added
  bench/longmemeval_retrieval.py (one store per instance, one memory per
  session, streaming loader for the 277MB file; abstention skipped per
  upstream protocol). Full hashing-embedder run: 22,407 sessions, 470
  evaluated, hit@10 0.7404 / recall@10 0.5794 / MRR 0.3911; preference
  slice weakest at hit@10 0.2333. Results in bench/longmemeval-results.md.
  8 harness tests; full suite 938 passed. Backlog P0-P3 now fully checked
  except maintainer-gated items (registry publish, PyPI upload, awesome-mcp
  PRs) and the fastembed reruns.
- 2026-12-11 — fastembed model reuse (loop tick 17): opening many stores in
  one process (benchmarks, batch jobs) no longer rebuilds the ONNX model per
  store. `embeddings.py` caches one `TextEmbedding` per model name per
  process (lock-guarded); `_load_fastembed` fast-paths on a cache hit.
  Pinned by test_fastembed_model_is_loaded_once_per_process; embedder
  identity suite green.
- 2026-12-11 — benchmark harness observability (loop tick 18): both smoke
  harnesses (LoCoMo, LongMemEval) gained `--progress-every N` (stderr
  progress every N records/conversations) and now stamp the report with the
  `embedder` actually used, so a results JSON is self-describing instead of
  relying on the filename. 4 new tests; harness suites green (19 passed).
- 2026-12-11 — LongMemEval fastembed rerun (loop tick 16b): same protocol
  under bge-small; totals identical to the hashing run (470 evaluated,
  22,407 sessions). Overall hit@10 0.7404→0.9766, recall@10 0.5794→0.9592,
  MRR 0.3911→0.8861; the hashing-weakest slice, single-session-preference,
  improves most (hit@10 0.2333→0.9333) and no slice regresses at session
  granularity — unlike turn-level LoCoMo cat-4 (tick 16a). Runtime 8,709 s
  CPU. Semantic section in bench/longmemeval-results.md; scratch dataset
  deleted. Fastembed follow-ups for both benchmarks are now complete;
  remaining backlog items are maintainer-gated (PyPI upload, MCP Registry
  publish, awesome-mcp PRs).
- 2026-12-11 — README measured-evidence surfacing (loop tick 19): the
  published numbers now live where evaluators look. "How it compares" gates
  cell updated to the current 948-test suite plus the LoCoMo/LongMemEval
  retrieval smokes; Benchmarking gained a retrieval-smoke table (hashing
  floor vs fastembed for both benchmarks, with per-file sources) labeled
  retrieval-not-QA, caveats included. Every figure verified against the
  committed results JSONs.
- 2026-12-11 — COMPETITIVE_LANDSCAPE honesty refresh (loop tick 20): the
  landscape doc no longer undersells the project it describes. 852→948
  tests; "Measured, gated engineering" now cites the full-protocol
  retrieval smokes (LongMemEval hit@10 0.7404→0.9766, LoCoMo
  0.2129→0.3063) with the single-hop regression stated; discoverability
  bullet reflects the fixed metadata (description/homepage/10 topics live,
  docs URL real, server.json validated) while keeping adoption/registry
  listing as honestly maintainer-gated. All figures verified against the
  committed artifacts and live repo metadata.
- 2026-12-11 — transport lifecycle coverage (loop tick 21): the weakest
  modules under the CI coverage gate were the transports (server.py 67.0%,
  http_server.py 69.7%). Added tests/test_serve_lifecycle.py (10 tests:
  serve() lock refusal with zero writes, lock release when stack build or
  store.close() raises, maintenance thread surviving failing tick/
  checkpoint with stderr reporting, graceful-shutdown flush + SystemExit(0)
  incl. flush-failure path, signal registration tolerance, daemon-thread
  cleanup) and tests/test_http_transport_live.py (9 tests: live guarded
  run_http listener — authed initialize 200, anon/wrong-token 401,
  oversized body 413 — plus current_tenant claim edges against the real
  MCP auth context). server.py 67.0%→93.5%, http_server.py 69.7%→100%,
  total branch coverage 88.1%→89.8% (gate floor 80%); suite 948→967 tests.
- 2026-12-11 — mypy gate restored (loop tick 22): the tick-17 fastembed
  cache typed its values as `object`, so `cached.embed(...)` failed the CI
  type gate (`"object" has no attribute "embed"`). The cache now holds the
  typed fastembed `TextEmbedding` (imported under TYPE_CHECKING so stdio
  deployments still never import fastembed) and `_shared_fastembed_model`
  is annotated. mypy clean over 29 files; full suite 962 passed/5 skipped.
- 2026-12-11 — CI trigger repair (loop tick 23): `.github/workflows/ci.yml`
  triggered only on pushes to `main`, but the default branch is `master`
  and all development lands on `bench/cluster-bootstrap-partial-corr` — so
  the advertised gates (ruff, mypy, coverage, mutation, hnsw-required)
  never ran where the work happens. Trigger now covers `master` and all
  branches (`'**'`); both workflows validated as YAML. First CI run on the
  working branch to be watched after push.
- 2026-12-11 — subagent audit fixes (loop tick 24): the first CI run on
  this branch failed every matrix job at the mypy step — the platform-
  guarded `msvcrt.locking` call lacked the `# type: ignore[attr-defined]`
  its `fcntl` twin already had, and the skipped coverage step failed the
  job. Fixed and verified under win32/linux/darwin mypy simulation +
  concurrency group added to CI. Reviewer fixes to tick-21 tests:
  serve() signal handlers neutralised in-process, live-HTTP fixture
  module-scoped to one daemon listener with an HTTP readiness probe.
  Claims corrections (948→967 tests; three README figures re-derived from
  bench/results.md cells; embedder-stamp wording; 13–261★ ranges; tick-5
  PyPI claim marked superseded). Release workflow gained a
  tag↔pyproject↔server.json↔package version-equality gate; duplicate
  CHANGELOG [0.1.3] heading dated; dist/ rebuilt fresh (twine PASS,
  LICENSE/NOTICE asserted in sdist). Mutation + hnsw CI jobs already
  green on the tick-23 run.
- 2026-12-12 — soak gate honesty (loop tick 25): CI run 48859530236 showed
  `test_j10_soak_reports_psutil_status_honestly` failing because the
  bounded-live workload in `bench/soak.py` skipped the RSS-growth conjunct
  when psutil was absent, so `validation_gate_passed` could be True with
  `rss_start_mb: n/a` — silent-pass dishonesty. Missing RSS now forces the
  gate False; pinned both ways (psutil present; psutil hidden simulating CI).
- 2026-12-12 — agent round 2 verified by main session: doctor marker-branch
  tests (`9b2f7b2`, no production defect), serve-http TenantError→exit 2
  fix + pin (`dd6184d`, `a3eb70f`; live probe confirms rc 2, no traceback),
  macOS tmpdir path fix in tenant-router test (`2305504`, test-side only).
  Skill agent re-tasked to the frontier-variance CI flake; serve-http agent
  re-tasked to the SQ8-hoisting timing failure; import agent's
  `store.link()` exact-int fix still in flight. Push + full CI re-run
  pending those two CI fixes landing.
- 2026-12-12 — CI run 48872274833 follow-up (loop tick 27): frontier fix
  (`2a59bea`) and soak fix held on all runners; mutation + hnsw gates green.
  SQ8 hoisting test still failed on ubuntu 3.11/3.14 — its warm-median
  timing arm (1.25x margin) measured true ratios ~1.17-1.24x there, while
  the tracemalloc allocation proxy passed everywhere. Timing demoted to a
  recorded warning; allocation peak is the gate (`2ca302a`, pushed).
  Pending re-tasks (serve-http and skill sessions not reachable by name
  this tick; re-issue when reachable): pin CLI fastembed-load failure
  path (`cli.py` ~244-251); audit `test_index_construction_is_not_
  reproducible` for hardware-dependent assertions.
- 2026-12-12 — CI/platform fixes landed (loop tick 28): `.gitattributes`
  pins `* text=auto eol=lf` (Windows CRLF license failures) and the
  construction-reproducibility premise became a recorded observation
  (macOS identical-builds failures) — both in `05c0d22`. CI run
  48875989331: ubuntu/windows/mutation/hnsw all green, macos 3.14 green,
  macos 3.11/3.12 still running at tick time. Agent round 3 verified:
  reembed identity pins (`65148ba`), supersede() exact-int fix
  (`4984a59`+`c0d88a5`). In flight: serve-http agent on CLI
  fastembed-load pin; import agent probing remember() item-field
  coercions (`created_ms`/`access_count`/explicit `id`).
- 2026-12-12 — boundary-truthfulness rounds verified (loop ticks 29-30):
  remember() field coercions + epoch-0 default rewrite fixed
  (`c63ad1b`+`169594f`), forget/update/get entry-point id validation
  (`9afa46d`+`ca45d0f`, import agent round 5; round 6 read-path sweep
  queued), CLI exception-boundary audit found and fixed three traceback
  escape classes — TOMLDecodeError, raw sqlite3.Error, OSError —
  (`1d19f00`+`03c5368`, serve-http agent). Perf-smoke write floor
  250→100/s after Windows runners measured 226-243/s (`87ac14d`). CI
  runs keep getting superseded by backlog pushes; the
  `cancel-in-progress` concurrency group means only the latest push's
  matrix completes — batch pushes from now on. In flight: server.py
  MCP exception-escape audit (serve-http), round-6 read-path sweep
  (import).
- 2026-12-12 — read-path ids + MCP boundary verified (loop ticks 31-32):
  related()/query(graph_from) reject non-integer ids (`0390d79`+
  `cbe275d`, import round 6); MCP handler boundary audit found no
  escape — FastMCP's ToolError wrap preserves OMN codes on both
  transports, pinned in test_stdio_conformance (`92379c0`, serve-http).
  CI 48879632337's only failure was the db-is-directory message pin
  (sqlite wording differs per platform); loosened to the exit-2
  contract (`7a4958a`). Batch `03c5368..7a4958a` pushed together;
  run 48881408939 in flight. In flight: HTTP transport escape audit
  (serve-http), numeric-param sweep (import round 7).
- 2026-12-12 — CI fully green (loop tick 34): run 48881408939 on
  `7a4958a` completed success — all 9 matrix jobs (3 OS × 3.11/3.12/3.14),
  mutation-gate, hnsw-required, benchmark-gate. First uninterrupted
  full-matrix pass since the tick-23 trigger repair; every diagnosed
  failure class (mypy platform annotation, soak honesty, frontier
  spread, SQ8 timing, macOS tmpdir, CRLF license, perf floor, sqlite
  message pin) is closed. Held batch `17104f3..e2602e7` pushed; its run
  in flight. HTTP boundary audit verified (`d5b6bbf`, no escape);
  import round 7 numeric sweep verified (`d65b485`+`e2602e7`).
  In flight: skills file-tool audit (serve-http), round-8
  search/update sweep (import).
- 2026-12-12 — skills atomicity + store remainder verified (loop ticks
  35-36): import_skill pre-validates every line against write policy
  before any forget/remember — a refused bundle writes nothing and an
  overwrite keeps the existing skill (`4a1d3ae`+`e0847d9`, serve-http;
  residual non-policy mid-loop partial-write noted, accepted). Store
  remainder typed validation: update_memory metadata, search sql,
  recall k/k_fetch/as_of, briefing limit, query_stats hours
  (`df7310b`+`52ea74a`, import round 8). CI 48883519399 fully green
  (second consecutive complete pass); batch pushed through `52ea74a`.
  In flight: doctor output-boundary audit (serve-http), tenancy/config
  + query-text sweep (import round 9).
- 2026-12-12 — tenancy/config boundary verified (loop tick 38): index
  suffix traversal guard + api-key digest shape validation in
  tenancy.py; direct-Config field-type validation in config.py
  (`84a6db9`+`6ae3cc0`, import round 9; load-path env coercions already
  typed). Flagged for a later round: validate_selector raises
  StoreError(OMN-002) where config siblings raise ConfigError — needs
  both call sites (config + embeddings) in one change. Batch pushed
  through `6ae3cc0`; CI 48887157592 in flight (ubuntu/mutation/hnsw
  green at tick time). In flight: doctor output-boundary audit
  (serve-http), embeddings sweep (import round 10).
- 2026-12-12 — doctor fail-closed + query-text verified (loop ticks
  39-40): doctor no longer reads db-is-directory or home-as-file as
  healthy (`6212068`+`dcc0a1b`, serve-http; marker-decode claim in that
  commit message corrected by its author — structural only). recall()/
  query() reject non-string text at store entry points (`9804566`+
  `33f0e1f`, import round-9 amendment). CI 48887157592 fully green
  (fourth consecutive complete pass); batch pushed through `33f0e1f`.
  In flight: validate_selector taxonomy unification (serve-http),
  embeddings sweep (import round 10).
- 2026-12-12 — embeddings + selector taxonomy verified (loop ticks
  41-42): encode() rejects bare-str/non-str inputs and HashingEmbedder
  validates dim at construction (`3e44e95`+`8382f86`, import round 10);
  validate_selector now raises ConfigError like every config.py sibling
  (`8cd23fc`+`d4793dd`, serve-http; embeddings site needs no translation,
  CLI surface unchanged). CI 48889115006 fully green (fifth consecutive
  complete pass); batch pushed through `d4793dd`. Boundary campaign
  status: store/tenancy/config/embeddings/skills/doctor/CLI/MCP/HTTP
  audited; remaining: db.py (import round 11), vector_index
  (serve-http). After those, the campaign closes — next areas are
  concurrency/stress and docs-claims freshness.
- 2026-12-12 — db.py boundary verified; campaign pivot (loop ticks
  43-44): db.connect() surfaces every failure as DbError (Path check,
  mkdir/connect wraps, sqlite3.Error translation, conn closed on all
  paths) (`56ac354`+`1919729`, import round 11). CI 48891428830 fully
  green (sixth consecutive complete pass); batch pushed through
  `1919729`. Import-side boundary campaign complete; round 12 opens
  the concurrency campaign (store serialization stress). In flight:
  vector_index audit (serve-http — last boundary sweep), round 12
  (import).

- [x] **Tick 46 (2026-12-12) — docs freshness + both agents land round 12 /
  hnswlib probe; boundary campaign fully closed, concurrency campaign
  first defect fixed.** Main session (tick task, non-overlapping docs):
  test-count claims in README.md:31 and COMPETITIVE_LANDSCAPE.md:89
  refreshed 967 → 1,293 (counted from clean `git archive HEAD`
  collection; live-tree count matched, agents' WIP had not changed it).
  Backlog historical 967 mentions kept as records.
- [x] **hnswlib update membership probe (serve-http, `3c039e8` pins +
  `a02f0d1` fix) — REACHABLE, it was broken end-to-end.** `HnswlibIndex`
  `mid in self.index` raised `TypeError` on EVERY `update()` call in
  this hnswlib build (no `__contains__`): `store.update_memory` on any
  hnsw home committed the row, then raised via `_after_commit`. Fixed
  with `_has_label` using `get_items` (RuntimeError = absent), capacity
  semantics unchanged. Store-level pin in `test_issue_fixes.py` written
  failing-first. Main-session verified diff + tests (170 passed across
  `test_hardening.py` + `test_issue_fixes.py`, ruff clean).
- [x] **Round 12 concurrency, first defect (import, `608e7ba` stress +
  `4f919e1` fix).** `MemoryStore.close()` was not exactly-once: racing/
  duplicate closes leaked raw `sqlite3.ProgrammingError` from a second
  flush on the closed connection, and ops arriving after close hit the
  dead connection raw. Now: first caller wins under `_op_lock`, sets
  `_closed`, flushes/closes; duplicates no-op; the `@_serialized` gate
  refuses outermost calls on a closed store with `StoreError` OMN-005
  (nesting-aware via lock ownership so `remember→remember_many` and
  `close→flush` continuations are unaffected; `close()` itself exempt);
  `_commit_or_rollback` tolerates rollback on a closed connection.
  In-flight ops finish atomically; committed rows survive reopen.
  Deterministic stress in `test_hardening.py` (155 collected there now).
  Main-session verified diff + tests.
- [ ] Held for batched push: `3c039e8`, `a02f0d1`, `608e7ba`, `4f919e1`,
  `ead2295` (+ this entry). CI run 48895013706 on `d558574` in flight
  (monitor `bswl03wor`); push when it completes green.
- [x] **Tick 47 (2026-12-12) — CI 48895013706 green (8th consecutive);
  batch pushed through `5920340` (monitor `biis0qu3q` on run 48896809965).
  Both agent reports (hnsw probe, round 12) verified this tick;
  confirmations queued to both sessions (they were mid-turn).** Agents
  in flight: serve-http on scoring/recall/entities boundary sweep;
  import on round-13 concurrency probes (checkpoint/flush races,
  close-during-flush incl. read-only path, two-instance same-home,
  recall-vs-forget).
- [x] **PyPI checklist re-verified (docs-claims campaign, main session).**
  Live PyPI latest still 0.1.2 (0.1.0/0.1.1/0.1.2). Fresh build from HEAD
  → `5920340`: wheel 156,996 B, sdist 833,553 B, twine PASSED both;
  clean-venv install smoke green (`__version__ == 0.1.3`, console script
  runs); METADATA carries `License-Expression: Apache-2.0`,
  `Requires-Python: >=3.11`, and the `mcp-name:` token. `dist/` (untracked)
  refreshed with the verified artifacts; checklist updated (tick-47 state,
  stale-artifact warning resolved — still rebuild if HEAD moves before
  upload). Upload + MCP Registry publish remain maintainer-gated.
- [x] **Tick 48 (2026-12-12) — CI 48896809965 FAILED all 9 matrix jobs on one
  pin; fixed.** `test_handler_closed_store_surfaces_as_tool_error` asserted
  the pre-round-12 raw sqlite wording `"Cannot operate on a closed
  database"`; the exactly-once close fix now surfaces typed
  `[OMN-005] store is closed` (strictly better, taxonomy-consistent).
  Pin + docstring updated to the typed contract; verified locally
  (10 passed, ruff clean). Same failure class as the earlier
  platform-wording pin loosening. Held commits: `c31b3fe` + this fix +
  this entry — pushed together, fresh CI run expected green.
- [x] **Tick 49 (2026-12-12) — round 13 + boundary sweep verified.**
  Import round 13 (`f3b1fa4` pins, `4e0bdb3` fix): close()-racing-flush
  raw ProgrammingError (round-12 gate exempted flush by name) and
  read-only diagnostic store recall/query writing to the mode=ro
  connection (AUDIT-I02 violation) — both fixed: gate exemption removed
  (nesting still admits close→flush), `_persist_index`/`checkpoint`
  no-op when closed, `_query_log_enabled` forced off for read-only,
  `run_recall(read_only=...)` threads store state (scope note accepted:
  store-only swallow would mask real writable-store errors). Serve-http
  sweep (`b7624b3` pins +302/+40/+24, `de8712d` fixes): config finite-
  float gate (NaN/inf/huge-int direct construction), entities non-str
  StoreError, recall exact-int k, scoring `_finite_number` (bool/str/
  NaN/inf rejected, Decimal admitted, lazy import avoids store↔recall↔
  scoring cycle). Main-session verified: hardening 158 passed, sweep
  files all pass, ruff clean. Re-tasked: serve-http → process-level
  concurrency (server.py/cli.py, new test_process_concurrency.py);
  import → round 14 index/threading probes (same-id update races,
  reembed∥recall, consolidate∥writes, hnsw persist∥close). Held:
  `f3b1fa4`, `4e0bdb3`, `b7624b3`, `de8712d` — push when CI 48898367847
  completes green (monitor `bg4b6n117`).
- [x] **Tick 50 (2026-12-12) — quiet tick.** Both agents mid-task
  (serve-http: process-concurrency probes, added `4388181` ruff-format
  commit; import: round 14). CI 48898367847 on `755f046` still in flight
  (one stale `queued` API read; run record itself shows in_progress,
  updated 23:38Z). Held batch grows: `f3b1fa4`, `4e0bdb3`, `b7624b3`,
  `de8712d`, `36d0db9`, `4388181` (+ this entry) — push when the run
  completes green.
- [x] **Tick 50b (2026-12-12) — CI 48898367847 fully green (all 11 jobs);
  held batch pushed through `28f0687`.** Monitor `bg4b6n117` closed;
  new monitor armed on the `28f0687` run. Agents still mid-task
  (process-concurrency probes; round 14) — no re-tasking this tick.
- [x] **Tick 51 (2026-12-12) — sibling-caught durability regression fixed
  (`b9498ab`); round 14 verified clean.** Serve-http's tick-47 sweep
  report flagged `test_clean_open_skips_reconciliation` failing at its
  pins-only baseline, attributing it to import's `4e0bdb3`. Main-session
  bisect (clean archives): green at `755f046` + `f3b1fa4`, red
  deterministically (8/8) from `4e0bdb3`. Root cause, two-layer:
  (1) round-13's `_closed` guard in `_persist_index` fires during
  `close()`'s own flush (`_closed=True` is set before flushing, conn
  still open) → every clean shutdown silently skipped the sidecar
  persist, leaving `index_dirty=1` and next-open always reconciling —
  a silent durability/perf regression, healed each open so no data
  loss, but violating the clean-open contract. (2) The guard existed
  because the `@_serialized` entry check runs *before* the lock blocks:
  a thread that passed while open could touch the dead conn after
  close finished (the gate comment claimed otherwise — it was wrong).
  Fix: post-acquire `_closed` re-check in the gate (entry-ownership
  keyed; `close→flush` nested continuation still proceeds with conn
  open), same pattern in bare `checkpoint()`; `_persist_index` guard
  removed. Verified: clean-open pin + racing-flush pin pass together
  (impossible under either prior version alone), 179 tests across
  hardening+issue_fixes, stdio/memory/portability green, ruff clean.
  CI 48899837902 (on `28f0687`) failed all jobs on this pin before the
  fix. Import notified urgently (its file changed; disjoint lines) and
  its round 14 accepted (`7d2bd9b`, clean probes, tests-only). Serve-http
  re-tasked: HTTP transport re-sweep under the typed-error regime.
  Held: `7d2bd9b`, `569b3a7` (serve-http process pins), `b9498ab` (+ this
  entry) — push when CI monitor re-arms on the new HEAD.
- [x] **Tick 52 (2026-12-12) — CI 48902150252 failed on mypy, not tests;
  fixed (`6537f36`).** All 9 matrix jobs + mutation-gate red from one
  error: `store.py:610 "RLock" has no attribute "_is_owned"` — the
  checkpoint() call site sits in a typed method (the gate's identical
  call at :204 is on an untyped receiver, never checked). Fix: shared
  `_lock_owned_by_caller()` helper used by both sites. Same commit:
  `_validate_texts` returns `list(texts)` — errors under local mypy
  2.3.1 (CI pins 1.19.1 and was unaffected); honest under both.
  Verified: `mypy omnidb_server/` clean (29 files), ruff clean,
  hardening/embeddings/issue_fixes pass. Also this tick: process-
  concurrency sweep verified (`569b3a7`, tests-only, 13 passed on
  re-run); import confirmed aligned (round-15 brief is its live task).
- [x] **Tick 53 (2026-12-12) — HttpGuard double-start defect fixed +
  regression pins; both agents re-tasked.** Serve-http HTTP re-sweep
  (`dd49b3a` pins, `2885f16` fix, `0e029e1` format): streamed-overflow
  path emitted a SECOND `http.response.start` when the app had already
  sent its start before the body crossed the cap — ASGI protocol
  violation, corrupt exchange on a real socket; latent only because
  FastMCP reads first. Fix: `response_started` latches only on
  client-reaching starts; guard-413 owed only when none reached the
  client; memory cap still enforced (app never sees overflow bytes).
  Agent's first cut regressed the read-first shape (swallowed start
  latched the flag) — caught by its own suite, corrected. Also probed
  clean: OMN-005 carry verbatim, chunked/declared cap edges, tenant/IP
  bucket independence both directions, Retry-After math. Main-session
  verified: 58 passed across guard+live+auth, ruff clean. Import's
  missing round-13 regression pins landed (`168128e`, fail pre-fix on
  4e0bdb3, pass on b9498ab) — verified. Re-tasked: import → round 15
  consolidation phase races (consolidation.py scope granted);
  serve-http → stdio transport re-probe under typed-error regime.
  Held: `168128e` (+ this entry); CI 48903324944 in flight on `31cadfc`
  (monitor `br3plq9r3`).
- [x] **Tick 54 (2026-12-12) — quiet tick; docs claims made durable.**
  Both agents mid-task (round-15 consolidation; stdio re-probe). Test
  recount from clean HEAD archive: 1,418 collected (125 added since the
  tick-46 refresh); instead of another exact figure destined to stale,
  README + COMPETITIVE_LANDSCAPE now claim “1,400+ tests” (`2b7f311`).
  38-mutant claim re-checked against gate roster — no drift. Held:
  `168128e`, `b6768cd`, `2b7f311` (+ this entry) pending CI 48903324944.
- [x] **Tick 55 (2026-12-12) — CI 48903324944 failed on TWO independent
  causes; one fixed, one flagged.** (1) Mutation gate: 78.4% (29/37) <
  85% floor with `Unkillable: []` — zero countable survivors; 8 scoring
  anchors (#02,03,04,08,11,12,13,14) had gone NOT_APPLICABLE when the
  tick-47 sweep rewrote `float()`→`_finite_number()` and renamed locals
  (`rrf_f`/`recency_w`/`freq_w`) in `scoring.final_score`. Re-anchored
  (`b51c902`); verified statically 38/38 anchors match sources (gate
  itself not run — agents active in tree; first-occurrence replace
  still lands on `final_score`, not the `temporal_term` repeats).
  (2) `test_run_http_retry_after_matches_bucket_math` got 400≠429 on
  all 9 CI jobs but passes 3/3 locally: whole sequence ran in ~1.3ms in
  CI; the hand-built 7th request (via raw `http.client`, unlike the 6
  via `_raw_request`) is rejected at transport layer before the limiter
  under CI's uvicorn. Flagged to serve-http with hypotheses + hardening
  suggestion (build 7th via `_raw_request`, assert body in message).
  Import committed round-15 pins (`a695b45`); serve-http committed stdio
  pins (`c28525a`) — both reports pending verification next tick. Held
  batch grows; push when next CI completes green.
- [x] **Tick 56 (2026-12-12) — round 15 + stdio re-sweep verified; both
  re-tasked.** Import round 15 (`a695b45` pins, `7f90238` fix): two
  consolidation defects — racing runs duplicated facts (10 rows for 5
  episodes; snapshot-before-mark interleaving) and a forgotten dedup
  candidate aborted the run mid-loop (OMN-021, facts left unmarked →
  duplicate re-distillation on retry). Fix: E_NOT_FOUND-scoped dedup
  fallthrough + whole-run `store.locked(refuse_closed=True)` (new
  `locked()` opt-in, post-acquire pattern from b9498ab; backup default
  unchanged). Scope extension to consolidation.py accepted (seam is
  genuinely there). Serve-http stdio (`c28525a`, pins only): all-12-tools
  closed-store pin caught consolidate as the sole raw escape pre-fix —
  import's fix closed it mid-task; pydantic coercion layer documented
  ("2"/True/2.0 coerced to the named row; strict mode deferred as a
  main-session decision); no stdio body cap (store cap refuses typed).
  Serve-http also hardened its Retry-After pin (`90637c6`: shared
  request builder, body in assert) for the CI-only 400. Main-session
  verified: diffs reviewed, hardening+stdio+http-live all pass, ruff
  clean. Re-tasked: import → round 16 (backup-under-close race,
  purge∥recall, locked() caller audit); serve-http → CLI typed-regime
  sweep (last un-re-swept boundary). CI 48905792508 in flight on
  `4b3527a` (monitor `bljinhah2`).
- [x] **Tick 57 (2026-12-12) — quiet tick; mutation roster health
  re-verified statically.** Both agents mid-task (round 16; CLI sweep).
  Full-roster `_apply` check: 38/38 anchors apply to current sources,
  EQUIVALENT id 33 intact — the tick-55 re-anchor holds across all
  three roster modules, not just scoring. (Gate itself still unrun in
  this tree per the no-concurrent-mutation constraint; CI 48905792508
  judges kill rates.) Held: `7534398` + this entry pending CI.
- [x] **Tick 58 (2026-12-12) — mutation gate PASSES 100% in CI
  (37/37 countable killed); Retry-After pin still 400s in CI because
  its hardening never reached that run.** CI 48905792508 on `4b3527a`:
  mutation-gate success at 100.0% — the tick-55 anchor re-alignment is
  vindicated end-to-end. All 9 matrix jobs failed on the single
  Retry-After pin (400≠429); the log shows the OLD hand-built request
  code — `90637c6` (shared builder + body in assert) was committed
  AFTER the tick-55 push, so that run never judged the fix. Pushed the
  held batch through `8bc6bcd` (incl. `90637c6`, import's `8998a42`
  round-15 pins, serve-http's `8e956fa` CLI pins + `e63d233` fix);
  monitor armed. Import's round-15 completion report verified against
  `8998a42` (tests-only; snapshot-exclusion + reopen-convergence pins;
  supersede-mid-run deliberately unpinned under the lock — accepted,
  it would assert implementation not outcome).
- [x] **Tick 59 (2026-12-12) — CLI typed-regime sweep verified.**
  Serve-http (`8e956fa` pins, `e63d233` fix, `8bc6bcd` spelling): one
  real defect — `consolidate --hours nan|inf|-inf` escaped cli.main's
  handled tuple as a raw traceback from `run_consolidation`'s `int()`
  math. Fixed at the dispatch seam with an isfinite gate → typed
  OMN-002 (consolidate.py untouched). Lock-held split pinned per
  command (7 read-only exit 0 / 11 owned exit 2), corrupt classes,
  numerics layering (argparse vs store gates). Main-session verified:
  diff reviewed, cli_ops 87 passed. Re-tasked → bench harness boundary
  sweep (last un-probed user-facing surface). Import round-16 pins
  committed (`c4dc8c1`), portability fix in flight. CI 48907237970 in
  flight on `8bc6bcd` (monitor `bwbbyzia5`) — judges the hardened
  Retry-After pin.
- [x] **Tick 60 (2026-12-12) — quiet tick.** Both agents mid-task
  (round-16 backup fix in `portability.py`; bench boundary test file
  appeared in tree). Test recount from clean HEAD archive: 1,490
  collected — the “1,400+ tests” floor phrasing holds, no docs edit
  needed. CI 48907237970 still in flight; held batch waits.
- [x] **Tick 60b (2026-12-12) — CI 48907237970 mixed matrix (5 red / 4
  green); Retry-After pin PASSES in CI.** Mutation gate green again.
  Two failures, both from round 15: (1) `test_llm_load_soak` readers-
  responsive — recall 0.546s vs budget: the whole-run `locked()` now
  spans the LLM extraction call, breaking the test's explicit premise
  (readers sail through during the round-trip) and, on the HTTP server,
  would stall all tenants' reads behind one slow LLM. Assigned to
  import: narrow the lock (snapshot → release for extraction →
  re-acquire with re-validation; exactly-once enforced at the mark
  seam). (2) `test_close_racing_flush_fails_typed` — `assert typed`
  empty on macOS: flusher outran close (scheduler-dependent premise);
  assigned: deterministic barrier/event sync. The hardened
  Retry-After pin (shared builder) passed everywhere — the CI-only
  400 class is closed.
- [x] **Tick 61 (2026-12-12) — quiet tick; bench pins verified
  failing-first.** Both agents mid-task (import: consolidation lock
  narrowing + backup fix; serve-http: bench harness fixes in tree).
  Serve-http's `66ae8c7` pins run from a clean HEAD archive fail as
  designed (bogus-embedder refusal, fastembed remedy path, soak
  unwritable output among them) — pin→defect mapping confirmed real;
  full verification when its fix commits land. Held batch still waits
  on import's lock fix before pushing.
- [x] **Tick 62 (2026-12-12) — bench harness sweep verified.**
  Serve-http (`66ae8c7` pins 22-failed pre-fix, `858516e` fixes): both
  retrieval harnesses tracebacked rc=1 on every dataset fault class
  (longmemeval's was a cryptic substring sentinel); unwritable --out
  tracebacked AFTER full runs; bogus embedder rc=1 raw. Now: operator-
  class catches only (OSError family, JSON/shape errors, typed errors),
  one-line exit 2 naming path/fault, no partial report files, F13
  preserved (programming errors still propagate). Main-session
  verified: boundary shape spot-checked in diff, 38 passed / 2 skipped
  on re-run, ruff clean. Re-tasked → rerank/fusion/tenant_schema
  boundary pass. Held batch (9 commits) still waits on import's
  lock-narrowing fix.
- [x] **Tick 63 (2026-12-12) — round 16 verified; both agents found
  ended mid-task and re-tasked in full.** Import round 16 accepted:
  `5a1d20a` diff matches report (backup `locked(refuse_closed=True)`,
  mkdir inside the locked section, system-temp staging), and the
  wider claimed set re-run green on main session (hardening +
  portability + foundation_v2 + issue_fixes + all three consolidation
  suites, 100%). Session events showed both agents delivered final
  reports then ended error_during_execution when the next briefs
  arrived — the tick-60 lock-narrowing brief and the tick-62
  internals brief were queued, never acted on. Confirmed in-tree:
  `consolidate.py` (singular filename) still wraps the whole run in
  `locked(refuse_closed=True)` across the LLM extraction call, and no
  commits exist after `0e87f1f` for the internals pass. Re-sent both
  briefs in full (delivered, turns started): import → three-phase
  lock (snapshot under lock → release for extraction → re-acquire
  with re-validation, exactly-once at the mark seam, dedup-pool
  re-check, `refuse_closed` on both acquisitions) + deterministic
  Event/barrier rewrite of `test_close_racing_flush_fails_typed`;
  serve-http → its own probed defect list (apply_reranker output-
  shape validation, fusion.rrf finite/typed weight+k gates,
  fts_match_query non-str) with end-to-end pins through `store.query`.
  Held batch now 10 commits over `8bc6bcd`; still unpushed — it would
  fail CI on `test_llm_load_soak` until the lock narrowing lands and
  verifies. Push + CI monitor on the new HEAD follow immediately
  after.
- [x] **Tick 64 (2026-12-12) — quiet tick; agents mid-task; docs +
  dist refreshed (main session).** Both agents running (import
  editing `test_hardening.py` for the de-flake; serve-http probing
  rerank/fusion usages before writing pins); no new commits, nothing
  to verify yet. Main-session work avoiding agent files: recount
  1,530 tests collected — docs floor claims bumped 1,400+ → 1,500+
  (README.md:31, COMPETITIVE_LANDSCAPE.md:89). `dist/` rebuilt at
  HEAD `77345e9` (wheel 161,080 B, sdist 862,538 B), twine PASS,
  clean-venv install + remember/recall smoke PASS; checklist dist
  section updated (was tick-47 build at `5920340`). Held batch now 12
  commits over `8bc6bcd` once this tick commits; still unpushed
  pending import's lock narrowing.
- [x] **Tick 64b (2026-12-12) — both re-tasked agents landed their
  pin/fix commits mid-tick; serve-http internals verified; import
  lock narrowing still in flight.** Serve-http: `c82521e` pins
  (49 failed / 49 passed pre-fix) + `c68a492` fixes — `apply_reranker`
  output-shape validation (typed OMN-002, chained), `fusion.rrf`
  finite/typed weight+k gates (closes NaN poisoning, k=-1
  ZeroDivisionError, k=-60 silent inversion), `fts_match_query`
  non-str typed refusal; `tenant_schema.py` pinned as controls,
  untouched. Main-session verified: diff reviewed, internals +
  scoring_hardening + unified_retrieval_contract green, ruff +
  format clean. Re-tasked → `llm.py` config-resolution boundary
  (last un-probed server module; brief queued behind its running
  turn). Import: `601c917` de-flake verified (5/5 main-session
  re-runs, tests-only); the `consolidate.py` three-phase lock
  narrowing (188 lines) is uncommitted in-tree and still being
  tested. Held batch now 15 commits over `8bc6bcd`; push still
  waits on the lock fix + soak green — then push all at once and
  arm CI monitor on the new HEAD.
- [x] **Tick 64c (2026-12-12) — lock narrowing verified; held batch
  PUSHED (17 commits, `8bc6bcd`..`2ef4c97`); CI monitor armed.**
  Import `2cde751` verified on main session: soak green (premise
  restored, no assertion change), consolidation suites + hardening +
  portability green, ruff clean, `store.py` untouched. Three-phase
  design as briefed (snapshot → unlocked extraction → write-phase
  re-validation with write-time dedup snapshot; exactly-once at the
  mark seam; `refuse_closed` on both acquisitions). Pushed the whole
  batch in one push per the batching rule; remote HEAD confirmed
  `2ef4c97`; CI monitor `bdp34n0yw` armed on that SHA. Import
  re-tasked → hnsw crash-durability campaign (subprocess hard-kill
  probes: mid-write, mid-flush, consolidation gap, corrupt/truncated
  sidecars; clean-close contract on hnsw). Serve-http on `llm.py`
  boundary (brief queued, picks up when its turn clears). Next tick
  reads the CI verdict; a red run gets diagnosed same-tick, a green
  run closes the round-15 fallout chapter.
- [x] **Tick 65 (2026-12-12) — CI 48931642670 mutation-gate red =
  anchor rot from the tick-55 format pass; re-anchored same-tick.**
  The run's test matrix was still in flight at diagnosis; the
  mutation job failed fast: #22/#35/#38 NOT_APPLICABLE (91.9% score
  but `--fail-na` default-true in CI). Root cause: serve-http's
  ruff-format pass in `c68a492` reflowed `fusion.py` — `#22` anchor
  `zip(rankings, weights)` no longer exists (now `checked_weights`),
  `#35/#38` anchored on the old two-line `_TOKEN_LINE` (now one
  line). Main-session fix in `scripts/mutation_check.py`: #22
  re-anchored to `checked_weights`, `_TOKEN_LINE` collapsed to the
  one-line comprehension. Verified: static apply-check 38/38;
  full serial gate run (single, nothing concurrent by design):
  37 killed / 1 equivalent / 0 N/A = 100.0%. Integrity note: the
  runner's post-run checksum flagged `scoring.py`, but byte-hashes
  match HEAD exactly — agents editing the shared tree mid-run
  (serve-http `llm.py`, import mid-probe) tripped the hash compare;
  no corruption landed. The never-concurrent rule stands vindicated:
  mutation runs must be solo. Agents: import probing hnsw sidecar
  format (`tests/test_crash_durability.py` appearing in tree);
  serve-http live-probing `llm.py` shapes (`llm.py` edits in tree).
  Anchor fix commits with tick 65; push rides the next batch once
  the test matrix verdict on `2ef4c97` is read (if red, its fallouts
  fold into the same push).
- [x] **Tick 65b (2026-12-12) — CI 48931642670 verdict: matrix 7/9
  green (soak holds in CI — round 17 closed); both reds are one
  purge-pin false positive on macOS.** `test_purge_racing_recall_
  and_writes_no_resurrection` failed on macos-3.11 and macos-3.12
  with `assert [38, 38, ...] == []`: the round-16 pin's racing
  reader still checks membership by ID (`h["id"] in victims`) while
  its reopen checks correctly use content. On macOS the writer
  lands post-purge and SQLite reissues freed victim ids to fresh
  rows — id 38 served 30/30 times is a live fresh-write row, not a
  resurrection (purge hard-deletes; tombstones can't be served).
  Test bug, not product. Diagnosis + content-based fix brief sent
  to import (fold into round 18; `tests/test_hardening.py` only).
  Serve-http landed `101724f` (llm pins, failing-first); its
  `llm.py` fix is in-tree mid-work. Held batch: 3 commits
  (`f6c206c`, `101724f`, `d048eaa`) — push waits on import's pin
  fix + serve-http's llm fix, then bumps remote past `2ef4c97`
  with all fallouts closed in one run.
- [x] **Tick 66 (2026-12-12) — serve-http `llm.py` pass verified;
  import still mid-round-18; mutation anchors re-checked clean.**
  Serve-http (`101724f` pins + `f5fb4cd` fix) verified on main
  session: diff matches contract (blank=unset via `_normalize_field`
  with ConfigError on non-str; present-but-invalid base URL refused
  by reusing config's SEC-A3-05 `_validate_llm_base_url` at the
  resolver seam — closes the direct-`Config(...)` smuggle path into
  consolidation's outbound POST; `probe()` skips non-str/blank ids;
  partial pair with autodetect off returned as-is, caller treats as
  unconfigured). llm_boundary + llm_resolve + config_llm_url +
  config_tenants_map + consolidation_contract green; ruff + mypy
  clean. Re-tasked → `http_server.py` wiring boundary (startup
  inputs, guard interplay/bypass check, HTTP error surface).
  Import: running (Edit/Bash cycles) — purge-pin content fix +
  crash-durability probes in flight (`tests/test_crash_durability.py`
  untracked in tree). Main-session checks: mutation anchors 38/38
  still apply after the tick-65 re-anchor; `scoring.py` worktree
  hash = HEAD (`7b4d4b79…`), the git "modified" flag is stat-only
  from agent writes (no content diff). Held batch: 5 commits over
  `2ef4c97` — push waits on import's pin fix (purge content check)
  landing; serve-http's http_server pins/fixes ride the same push.
- [x] **Tick 66b (2026-12-12) — llm-fix fallout swept: 8 fixture
  failures from the new SEC-A3-05 resolver gate.** Serve-http's
  report (crossed with tick 66's verification) flagged 9 tests in 8
  files still using `llm_base_url="http://llm.local/v1"` — now
  refused as cleartext-to-remote at `resolve_llm_config`. Main
  session confirmed exactly that failure class (ConfigError
  traceback; 8 FAILED across scope/tenant/consolidate/enhancements/
  issue_fixes/audit_lead/audit_remediation — my tick-66 subset had
  missed scope/tenant/enhancements/issue_fixes/audit). Mechanical
  fix `a46680e`: `http://llm.local/v1` → `https://llm.example/v1`
  in those 7 files, re-run green incl. `test_config_llm_url` (its
  llm.local sites deliberately kept — they test the refusal) +
  llm_boundary/resolve. `tests/test_hardening.py:147` site routed
  to import with its purge-pin content fix. Headline defect
  accepted: direct `Config(...)` construction previously POSTed
  the Authorization header + episode transcript in cleartext to a
  hostile base URL (`llm_used=True` on a schemeless endpoint) —
  now refused typed before any POST. Held batch: 7 commits over
  `2ef4c97`; push still waits on import's two test fixes.
- [x] **Tick 67 (2026-12-12) — quiet tick; both agents mid-task.**
  Import running (Bash probe cycles): crash-durability draft in
  tree (451 lines, 13 tests), but neither CI-blocking test fix has
  landed yet — purge reader still id-based (line 1558), line 147
  still `llm.local`. Serve-http consumed the tick-66b ack; the
  `http_server.py` wiring brief is next in its queue. Main-session
  check (disjoint, archive-clean): `git archive HEAD` of the held
  batch re-runs green across the 12 relevant suites (llm boundary/
  resolve, config_llm_url, consolidation scope/tenant/contract,
  consolidate, enhancements_p1, issue_fixes, audit_lead/
  remediation, retrieval_internals) — the committed batch is
  self-consistent and does not depend on uncommitted agent work.
  Only known-red at HEAD remains the purge pin (import's fix in
  flight). Held batch plus this entry; push on import's landing.
- [x] **Tick 68 (2026-12-12) — quiet tick; import nudged (push
  blocked on its two test fixes); serve-http `AuthSettings` seam
  confirmed structurally.** No new commits; both agents running.
  Import: durability draft unchanged since tick 67 (451 lines,
  mtime 10:28), purge reader still id-based, line 147 still
  `llm.local` — priority nudge sent sequencing the two
  `tests/test_hardening.py` fixes ahead of durability probes
  (queued behind its running turn). Serve-http mid-probe on
  `http_server.py`: bare-store injection reaches `uvicorn.run`
  (detonates only inside a request), plus two open probes
  (FastMCP `Settings` error e2e; banner-vs-bind). Main-session
  structural confirmation for the first: `cli.main`'s handled
  tuple lacks pydantic `ValidationError`, so an `AuthSettings`
  refusal in `build_registry`/`run_http` escapes `serve-http` as
  a raw traceback (rc=1) instead of exit 2 — lead + fix-home options
  handed to serve-http as owner (translate in-module vs cli.py
  tuple line for main session). No edits by main session (probe
  ownership respected). Held batch: 9 commits + this entry.
  Addendum same tick: serve-http landed `d6108fd` pins
  mid-verification — 42 failing-first (run_http host/port/registry/
  store/body-cap/rate gates, build_registry home gate, verifier +
  tenant-claim refusals), mapping confirmed real on main-session
  re-run; fix half in its next turn. Held batch 11 commits.
- [x] **Tick 69 (2026-12-12) — serve-http http fix in-tree green;
  import active but the two blocking test fixes still unlanded —
  firmer grace note sent.** Serve-http: `http_server.py` fix drafted
  in-tree (+97/−5), agent reports all 60 pins green, adjacent sweep
  running; commit expected next turn. Import: durability probes
  demonstrably running (fresh /tmp probe files 10:48, test file
  growing), but `test_hardening.py` untouched — purge reader still
  id-based, line 147 still `llm.local`. Priority nudge from tick 68
  queued unanswered behind its turn; tick-69 follow-up sets the
  boundary: land the two specified edits this tick or main session
  applies them mechanically and import owns diff review. Held
  batch: 12 commits; push blocked on those two lines.
