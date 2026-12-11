# Consolidation contract: ADD-only

Consolidation distils episodic memories into semantic facts
(`omnidb_server.consolidate.run_consolidation`). It follows a Mem0-style
**ADD-only** contract: a consolidation run may *add* facts, and it may
*refresh* a near-duplicate fact in place — it never deletes, forgets, or
supersedes a memory. Deletion stays an explicit operator/agent action
(`forget`, `supersede`), never a side effect of distillation.

## What a run may do

- **Append.** Each validated fact that is not a near-duplicate of a live
  semantic memory is written as a new row (`store.remember`, kind
  `semantic`) carrying provenance metadata: `origin: "consolidation"`,
  `source_episodes` (the ids of the episodes that produced it), and
  `confidence`.
- **Refresh in place (the one bounded exception).** A fact that matches a
  live semantic memory at cosine ≥ 0.92 (`_DEDUP_COSINE`, same tenant, same
  agent scope) updates that row instead of appending a copy: the row's
  content becomes the newest fact wording, and the provenance keys above are
  *merged* into its metadata. Merging is `dict.update` semantics — every
  pre-existing key (`entities`, custom tags, …) survives the refresh; only
  `origin`/`confidence`/`source_episodes` are (re)written.
- **Mark episodes consumed.** Episodes a successful chunk actually fed to the
  extractor get `metadata["consolidated"] = True`. Unmarked episodes are
  retried on the next run; marking never deletes or edits episode content.

## What a run never does

- Never deletes or soft-deletes any row (`deleted_ms` untouched).
- Never supersedes or rewrites a row outside the dedup match above — in
  particular it never edits episodic rows' content, and never touches a row
  in another tenant or agent scope.
- Never removes a fact because a later episode contradicts it. A
  contradiction becomes a second semantic fact; resolving it is the
  `supersede` operation's job, invoked deliberately.
- On LLM failure a chunk contributes nothing: its episodes stay unmarked
  (retryable), other chunks still commit, and if every chunk fails the run
  reports `code: "OMN-013"` with no writes at all.
- `dry_run=True` runs the full pipeline (sanitize, budget, extraction,
  validation, dedup matching) and reports `would_create` /
  `would_deduplicate` without touching the store.

## Honest caveats

- The dedup refresh is a content *rewrite*, not a pure append: the newest
  wording wins, and the previous wording is not retained on the row (it
  remains in the source episodes, which are marked but never deleted).
- Dedup coverage is a window, not a whole-table guarantee: candidates are
  the most recent 500 live semantic rows per scope (J-03), so a duplicate
  older than the window appends a second copy rather than refreshing.
- Facts below `consolidation_min_confidence` are dropped before either path.

The behavioural pins live in `tests/test_consolidation_contract.py` (this
doc) alongside the pre-existing provenance/dedup suites
(`test_supersession.py`, `test_consolidation_scope.py`,
`test_consolidation_tenant.py`).
