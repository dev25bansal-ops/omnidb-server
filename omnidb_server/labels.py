"""Named edge-label presets (the vocabulary `link` writes, `related` reads).

Edge labels in OmniDB are free-form strings: the `edges` table's `label`
column has no CHECK constraint, the graph leg treats every label alike, and
`related(label=...)` matches exactly. That freedom is the design -- a typed
schema would be a breaking migration for a cosmetic gain. What was missing
was discoverability: an agent writing links picks labels ad hoc
(`"related"`, `"context"`, `"x"`...), and the same semantic relation ends up
under five spellings, so `related(label="supports")` silently misses the
rows tagged `"supporting"`.

`EDGE_LABEL_PRESETS` is the shared vocabulary -- the subset of memory-graph's
SOLVES/CAUSES-style labels that maps onto things agents actually record --
plus the labels this codebase already uses. It is advisory, not enforced:
any string remains a legal label; the presets exist so agents converge on
the same names and `related(label=preset)` finds what they wrote.

Surface:
  - `store.schema()` returns them under `edge_label_presets` (each preset
    with a one-line `meaning`), next to the tables/notes/examples an agent
    already introspects before writing.
  - `related(label=...)` accepts a preset name and is otherwise unchanged.
  - The `link` MCP tool / `related` MCP tool and `omnidb-server link`
    document the vocabulary in their help text.
"""
from __future__ import annotations

__all__ = ["EDGE_LABEL_PRESETS", "DEFAULT_LABEL"]

#: The label `link()` writes when the caller does not pick one. Unchanged
#: since v1 -- renaming the default would strand every existing graph under
#: a filter nobody passes.
DEFAULT_LABEL = "related"

#: Preset name -> one-line meaning. Insertion order is the display order in
#: `schema()`. Keep labels lowercase snake_case: they are matched exactly
#: (case included) by `related(label=...)`, so casing drift is a miss.
EDGE_LABEL_PRESETS: dict[str, str] = {
    "related": "generic association (the default)",
    "supports": "src is evidence for dst",
    "contradicts": "src disagrees with dst",
    "causes": "src brings about dst",
    "solves": "src resolves dst (a problem/question memory)",
    "depends_on": "src requires dst",
    "context": "src situates dst (background for dst)",
    "derived_from": "src was extracted/distilled from dst",
    "supersedes": "src replaces dst (cf. the supersede() operation)",
    "references": "src cites or mentions dst",
}
