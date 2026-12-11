# Export / import parity

`omnidb-server export` / `omnidb-server import` move a tenant's memories
between homes as JSONL (`portability.export_jsonl` / `import_jsonl`). This note
is the contract: what a roundtrip preserves, what it deliberately drops, and
where to go for the lossless path instead.

## Preserved exactly

- **Memory rows, original ids included.** `id`, `kind`, `content`,
  `metadata` (parsed JSON, so the auto-extracted `entities` list rides along),
  `created_ms`, `access_count`, `agent_id`, `trigger_patterns`. Ids are
  preserved explicitly, so edges keep pointing at the same rows after a move.
- **Edges whose both endpoints are in the export** — `src`, `dst`, `label`.
  An edge is only written when both endpoints match the export filter, so an
  import can always satisfy the foreign keys.
- **Recall behaviour.** FTS postings are rewritten by the import into the
  restoring tenant's own table, and vectors are re-encoded by the destination
  store's embedder (`index.add`, flushed via the normal commit path). A
  restored home answers `recall`/`related` the same as the source for the
  rows it holds.

## Deliberately dropped (by design, not by accident)

- **Soft-deleted and superseded rows.** Export filters
  `deleted_ms IS NULL AND superseded_by IS NULL` unconditionally, and drops
  every edge touching them. The export is the *live* memory; tombstones do
  not travel.
- **Vectors themselves.** JSONL carries rows, never sidecars. Vectors are
  re-encoded on import under the *destination* home's embedder identity —
  which is the point: an export made on a `hashing` home imports cleanly into
  a `fastembed` home, and the rows are the source of truth either way.
  Embedder identity lives in the home's `meta` table and is never exported.
- **Access timestamps.** `last_accessed_ms` is not in the export record;
  imported rows start with `access_count` preserved but access recency reset
  (the frequency half of the rerank survives, the recency half restarts).
- **Edge timestamps.** `edges.created_ms` is not exported; imported edges are
  stamped with the import time. Labels, endpoints and multiplicity survive.
- **Tenant membership travels by argument, not by record.** Export is scoped
  to one tenant (`--tenant`); import writes into one tenant
  (`import --tenant`). The JSONL carries whatever tenant the caller named —
  there is no per-record tenant field to smuggle across.

## Rules that keep the roundtrip honest

- **Import refuses a non-empty home** (`OMN-005`). Explicit ids would collide
  with existing rows; point `--home` at an empty directory.
- **All validation happens before the first write.** Content policy, kind,
  metadata shape, duplicate ids, and dangling edge endpoints are checked
  against the whole file up front; the insert itself runs in one transaction
  that rolls back completely on any sqlite error (AUDIT-I04). A rejected
  import leaves the destination untouched.
- **Export is atomic.** The JSONL is written to a sibling temp file, fsynced,
  and renamed over the target — a crash mid-export leaves either the previous
  file or the complete new one, never a truncated mix.

## When you need lossless

Use `backup` (physical snapshot: SQLite online-backup plus the vector
sidecars, `index_dirty=1` so a restore reconciles vectors from rows). Backup
is same-home disaster recovery; export/import is the portable, inspectable,
embedder-agnostic move between homes. See `omnidb-server backup --help`.
