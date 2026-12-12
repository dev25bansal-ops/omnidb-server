# PyPI release checklist

State verified 2026-12-12 (loop tick 47; first verified tick 13). Everything
except the upload step was executed against the current tree; the maintainer
runs the upload.

## Current upstream state (verified live)

- PyPI project `omnidb-server` exists; **latest release is 0.1.2**
  (wheel `omnidb_server-0.1.2-py3-none-any.whl` 99,777 bytes + sdist
  92,146 bytes; releases 0.1.0 / 0.1.1 / 0.1.2 present).
- The repository is at **0.1.3** (`pyproject.toml`), so `pip install
  omnidb-server` today yields 0.1.2, not the code in this repo. The README
  install instruction is correct as a command; it is one release behind
  until 0.1.3 (or a version bump) is uploaded.

## Verified locally against this tree (tick 47)

```bash
python -m build --wheel --sdist --outdir _dist_tmp   # clean build
python -m twine check _dist_tmp/*                    # both PASSED
```

Wheel inspection (`omnidb_server-0.1.3-py3-none-any.whl`, 156,996 bytes):
console script `omnidb-server = omnidb_server.cli:main` present;
`License-Expression: Apache-2.0`; project URLs point at the real repo;
`Requires-Python: >=3.11`; and the long description contains
`mcp-name: io.github.dev25bansal-ops/omnidb-server` — the token the MCP
Registry checks on PyPI to verify ownership of
`io.github.dev25bansal-ops/omnidb-server` in `server.json`. (The live 0.1.2
description lacks the token; it appears on PyPI with the next upload.)

Clean-venv smoke: fresh venv + `pip install <wheel>` →
`omnidb-server --help` runs, `omnidb_server.__version__ == "0.1.3"`.

## Maintainer steps to finish the release

1. (Optional, recommended) bump `version` in `pyproject.toml` and
   `omnidb_server/__init__.py` — the repo has moved substantially since
   0.1.2; a patch bump is the maintainer's call.
2. Rebuild + re-check (commands above); confirm `twine check` passes.
3. Upload with the maintainer's PyPI credentials (TestPyPI first if desired):

   ```bash
   python -m twine upload _dist_tmp/*
   ```

4. Verify <https://pypi.org/project/omnidb-server/> shows the new release
   and that its description contains the `mcp-name:` token.
5. Publish the MCP Registry listing (needs the interactive GitHub login):
   install `mcp-publisher`, `mcp-publisher login github`, then
   `mcp-publisher publish` from the repo root (`server.json` is ready and
   already validated against the 2025-12-11 schema; its `version` must
   match the uploaded PyPI version).
6. Update the README install note if the version line changes.

## dist/ state

`dist/` (untracked) now holds the tick-64 verified build (wheel 161,080 B,
sdist 862,538 B), rebuilt at HEAD `77345e9` and re-verified (twine PASS,
clean-venv install + remember/recall smoke PASS). Rebuild and re-check
anyway before uploading if HEAD has moved; never upload from `dist/`
unverified.
