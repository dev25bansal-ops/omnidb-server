# OmniDB vs the world — where it is better, where it is not

Research pass, 2026-12-11 (OmniDB-internal facts refreshed the same day
through loop tick 23; competitor star counts remain fetch-time figures).
Sources: GitHub (repo metadata + READMEs via `gh`/fetch), Hugging Face
API, vendor docs. Star counts are live GitHub figures at fetch time.
OmniDB facts are from the running code and committed bench artifacts
(config defaults verified by instantiating `Config`; test count and
retrieval numbers verified against the suite and results JSONs).

## The honest headline

OmniDB is **not** the most popular, most featured, or most scalable agent
memory system in the world — Mem0 (70k★), LangChain (150k★), Letta (26k★),
Zep/Graphiti (33k★), Qdrant (36k★) and Chroma (30k★) dwarf it on reach.
What OmniDB *is* better at is a specific, defensible niche: a
**single-process, local-first, MCP-native memory server that fuses
relational + lexical + dense-vector + graph retrieval in one ranked call,
with per-tenant isolation enforced in the storage layer, crash recovery
from a single source of truth, and research-grade evaluation discipline**
— with no server to run, no cloud account, and no per-query LLM cost.
Discovery remains its weakest point: the repo metadata gaps this pass
found (empty description, no topics, placeholder docs URL) are fixed,
but adoption itself is still near zero — no registry listing is live
until the maintainer-gated PyPI upload and MCP Registry publish land.

## Competitor landscape (verified)

### Tier 1 — ecosystems and platforms (not direct substitutes)

| Project | ★ | What it is | Why it is not OmniDB's lane |
|---|---:|---|---|
| LangChain | 150,636 | Agent engineering platform | Framework/scaffolding; memory is a component you assemble, not a server you run |
| Mem0 | 70,337 | Hosted memory layer + OSS SDK | Headline benchmarks (LoCoMo 92.5 etc.) are the managed platform's, with proprietary optimizations the OSS SDK does not ship; defaults to OpenAI LLMs/embeddings, per-token cost per memory operation |
| Qdrant | 35,982 | Massive-scale vector DB server | Client-server (Docker/cloud); no MCP server in the repo; a store, not a memory system — no episodes, kinds, consolidation, or agent workflow |
| Graphiti (Zep) | 33,467 | Temporal knowledge-graph toolkit | Needs Neo4j/FalkorDB/Neptune + a strong LLM for extraction; reference MCP/REST servers carry no auth and are explicitly not production services; tenancy/access control is the deployer's job |
| Chroma | 29,858 | Vector search infrastructure | Same class as Qdrant: a database, not an agent-memory server |
| Letta | 25,711 | Stateful-agent platform (ex-MemGPT) | It *is* the agent (harness, channels, cloud identity); memory is inseparable from its runtime. OmniDB is the memory layer you attach to any agent |

### Tier 2 — direct MCP-memory competitors

| Project | ★ | Stack | vs OmniDB |
|---|---:|---|---|
| memory-graph | 261 | TS/Bun, FalkorDB-Lite default (Cypher), SQLite "simulated" fallback | Richest typed-relationship model (SOLVES/CAUSES/CONTRADICTS…) and temporal queries, but the graph is the *only* strong leg — no hybrid BM25+dense RRF as the primary path, no per-tenant FTS/vector isolation comparable to OmniDB's, one shared DB across projects by default |
| MnemosyneOS/mnemosyne | 40 | Python, SQLite, zero deps, 52 MCP tools | Closest philosophical twin: local-first SQLite, offline embedder, no paywall. But: one-file-per-scope isolation rather than in-store tenant fencing, no mutation/coverage gates published, no crash-recovery reconciliation story, no measured fusion tuning |
| mtrnix/metronix-memory | 107 | Python MCP server | Self-hosted durable recall; thinner public detail than OmniDB's documented invariants |
| PiGrieco/mcp-memory-server | 66 | Python | Early-stage; no comparable gate/reporting discipline visible |
| sdimitrov/mcp-memory | 64 | JS + Postgres/pgvector | Needs a Postgres server — not single-binary local |
| IzumiSy/mcp-duckdb-memory-server | 60 | TS + DuckDB | DuckDB backend; single-engine, no graph leg, no multi-tenancy story |
| iAchilles/memento | 13 | JS, SQLite + FTS5 + sqlite-vec | Closest storage twin (same SQLite+FTS5) but sqlite-vec is brute-force KNN (pre-v1, "expect breaking changes", no ANN) vs OmniDB's hnswlib sidecar with measured recall sweeps |
| danielmarbach/mnemonic | 32 | TS, markdown+JSON+git | No database at all — semantic search over files; no vector index, no fusion, no tenancy |

### Tier 3 — building blocks OmniDB deliberately reuses or benchmarks against

- **sqlite-vec** (8,295★, C): brute-force KNN in SQLite. OmniDB's own
  `BruteForceIndex` covers this case; hnswlib adds ANN scale on top.
- **USearch** (4,423★, C++): OmniDB's benchmark corpus covers the
  SQ8+rerank design space it pioneered.
- **Hugging Face models**: searched `agent memory` — results are
  negligible (top hit 39 downloads). HF's role for this ecosystem is
  embedders/rerankers (e.g. `BAAI/bge-reranker-v2-m3`, 13.2M downloads),
  which OmniDB's bench harness pins by exact revision SHA. No HF-hosted
  agent-memory *system* competes with any of the above.

## Where OmniDB is genuinely better

1. **One ranked list from four legs.** `query()` returns a single ranked,
   provenance-attributed (`sources`) result fusing dense (hnswlib,
   ef=128 measured), lexical (FTS5 BM25, per-tenant IDF), and graph
   (bounded expansion, weight 0.3 — the measured switch point), with
   relational kind/agent/metadata filters applied inside the same call.
   memory-graph has graph+search but not hybrid RRF fusion; Mnemosyne
   has SQLite+vector+graph in one file but no published fusion tuning;
   Mem0/Zep fuse too, but behind an LLM extraction call per memory.
2. **Tenant isolation in the storage layer, not the API layer.**
   Per-tenant FTS5 tables, per-tenant vector sidecars, tenant-fenced
   graph joins (both endpoints), an `unscoped` capability gate on raw
   SQL (capability, not tenant *name* — the ADR-08 lesson), SHA-256 +
   `compare_digest` credential resolution, and a spec-level tenant
   smuggle rejection. memory-graph shares one DB across projects by
   default; Graphiti leaves tenancy to the deployer; Mem0's tenancy is
   a hosted-platform feature.
3. **Crash recovery by construction.** Rows are the source of truth;
   vectors are always re-derivable. `index_dirty` / `pending_reembed` /
   `compaction_due` markers + reconciliation-on-open heal sidecar loss,
   torn writes, and interrupted re-embeds — verified live (delete a
   tenant sidecar, reopen, recall still finds the row). Most Tier-2
   competitors document no equivalent.
4. **Measured, gated engineering.** 1,500+ tests, branch coverage ≥80%
   enforced in CI, a 38-mutant mutation gate at 100% over
   non-equivalent mutants, and a pre-registered 660-contrast held-out
   study (query-disjoint split frozen before any model ran, Holm
   correction, query-clustered bootstrap, partial-correlation headroom
   analysis). On top of the gates it now publishes full-protocol
   *retrieval* smokes (not QA accuracy): LongMemEval-S session-level
   hit@10 0.7404 under the offline hashing embedder rising to 0.9766
   under fastembed/bge-small (470 questions, 22,407 sessions), and
   LoCoMo turn-level hit@10 0.2129→0.3063 (1,531 questions) — the honest
   version of the headline numbers Tier 1 advertises, with the
   single-hop regression under semantics stated rather than tuned away.
   The regression pass this month caught a real defect
   (graph-probe join order, 12.8 ms → 0.27 ms) *because* the perf gate
   exists. No Tier-2 competitor publishes comparable gate numbers.
5. **Zero marginal cost and zero ops.** Single `pip install`, stdio by
   default, offline hashing embedder that never downloads, opt-in HTTP
   that refuses to start without credentials. Mem0/Letta/Zep's managed
   tiers and Qdrant/Chroma servers all cost money, tokens, or ops.

## Where OmniDB is worse — stated plainly

- **Adoption/discoverability**: near-zero adoption and no live registry
  listing yet. The mechanical gaps found at fetch time (empty repo
  description, no topics, placeholder documentation URL in
  `pyproject.toml`) are fixed, and `server.json` is validated and ready —
  but the PyPI upload and MCP Registry publish are maintainer-gated, so
  competitors with 13–261 stars and registry listings still win every
  discovery surface.
- **Memory intelligence**: Mem0 (LLM extraction, entity linking,
  temporal reasoning) and Zep (bi-temporal facts, invalidation) *understand*
  conversation; OmniDB stores rows and retrieves them — its
  "consolidation" is an optional stub-grade LLM distillation, and facts
  are machine-generated/unreviewed by design disclosure. memory-graph's
  typed causal relations (SOLVES/CAUSES/CONTRADICTS) are richer than
  OmniDB's label strings.
- **Scale**: Qdrant/Chroma/USearch-class systems exist for billions of
  vectors and distributed serving. OmniDB is one-writer-per-home,
  full-sidecar-rewrite persistence, explicitly "one agent session
  locally". sqlite-vec/Mnemosyne match its locality; nobody should pick
  OmniDB for a multi-node deployment.
- **Ecosystem integrations**: Mem0/Letta ship SDKs, dashboards, and
  hosted control planes; OmniDB ships a CLI + MCP tools + docs. Teams
  wanting a dashboard or a vendor SLA will choose elsewhere.
- **Benchmark pageantry**: Mem0 publishes LoCoMo/LongMemEval QA
  headlines; OmniDB publishes honest *retrieval* numbers for the same
  benchmarks (above) plus a *negative-ish* CE result (fusion gains are
  corpus-dependent; condensed nDCG collapses). That is scientifically
  better and commercially worse.

## Verdict by use case

| If you need… | Pick | Why |
|---|---|---|
| Local-first MCP memory for one agent/team, no server ops, tenant-safe, proven gates | **OmniDB** | Only Tier-2 system with all four legs fused + storage-layer tenancy + crash recovery + published gates |
| Hosted memory with dashboard/SLA for a product | Mem0 / Zep Cloud | Managed extraction, temporal reasoning, support |
| Stateful agents that own their memory lifecycle | Letta | The agent *is* the platform |
| Temporal knowledge graph over events | Graphiti/Zep | Bi-temporal edges are its core strength |
| Typed causal graph for coding agents | memory-graph | SOLVES/CAUSES relations, temporal queries |
| Billion-scale vector infra | Qdrant / Chroma / USearch | Distributed ANN at scale |
| Zero-dependency SQLite memory, minimal ops | Mnemosyne | Closest twin; simpler, less battle-tested |
| In-SQLite brute-force vectors | sqlite-vec | The building block itself |

## Sources

- GitHub search + repo views (`gh search repos`, `gh repo view`):
  mem0ai/mem0, letta-ai/letta, getzep/graphiti, qdrant/qdrant,
  chroma-core/chroma, langchain-ai/langchain, asg017/sqlite-vec,
  unum-cloud/USearch, memory-graph/memory-graph, MnemosyneOS/mnemosyne,
  and the Tier-2 list above.
- Hugging Face API: `models?search=agent memory`, `search=bge-reranker`.
- OmniDB: `Config` defaults at `7e31e3a`; regression history in
  `REGRESSION_REPORT.md` (untracked).
