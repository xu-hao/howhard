# Contributor workflow

Track every repository change with a descriptive issue, and report its number with a
sentence describing the work. Develop and validate in an issue-specific worktree from
`main`, preserving unrelated changes. The initial implementation is tracked by issue #1,
which specifies the model and effort selector; issues #2–#9 specify its packaging,
models, storage, selection, cache, transfer and behavioral acceptance tests.

```sh
git worktree add -b issue-N-description ../howhard-issue-N main
cd ../howhard-issue-N
python -m venv .venv
.venv/bin/python -m pip install -e '.[test,docs]'
agc run --label "howhard tests" --resource cpu=1 -- .venv/bin/python -m pytest
```

On native Windows (PowerShell):

```powershell
git worktree add -b issue-N-description ..\howhard-issue-N main
cd ..\howhard-issue-N
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[test,docs]"
.\.venv\Scripts\python.exe -m pytest -q -rs
```

`py -3` runs the newest Python 3 that the launcher finds, and it must be 3.11 or later.
`py --list` shows the installed versions; `py -3.12`, for example, picks one.

Use the local AGCoord installation for checks and declare resources. `.agcoord/overflow.json`
and `.agcoord/Dockerfile` declare the Python 3.12 toolchain image (with pre-warmed
embedding and reranker model caches) so portable `agc run` checks can overflow without
a host virtual environment, while `[gate]` keeps `no_overflow = true` in `agcoord.toml`
for `scripts/check`. Do not submit nested coordinator commands from admitted jobs. Tests
use synthetic configs and log files in
their own temporary directories, exercise public behavior, and own all state they create.
Selection tests use fixed seeds and explicit fixture forecasts; never spend provider tokens in checks.
Limit BLAS to the granted CPU count when running numerical checks.

Update the affected canonical documents, list new documents in the index, and record
user-facing changes in `CHANGELOG.md`. `AGENTS.md` is the canonical instruction source;
`CLAUDE.md` is its relative symlink (on Windows checkouts with `core.symlinks=false`,
Git materializes `CLAUDE.md` as a plain file containing `AGENTS.md`; `scripts/verify-wheel.py`
and `scripts/check-plugins.py` accept that plain-file checkout only on `win32` when its
contents match `AGENTS.md`, while POSIX checks require the symlink). Other agents read
the top-level instructions too.

The complete POSIX validation command is `scripts/check`. It runs tests, builds both
distributions, verifies wheel contents/version and builds Sphinx with warnings treated as
errors. Gate and publish through a single `agc land` request using that command when a
change is ready to land. Never push directly to the target branch or bypass the
coordinator verdict. Documentation-only changes follow the narrower exemption in
the root guardrails. End changed work with the [session handoff](session_handoff_format.md).

## Platform CI and host-specific checks

| Environment | Checks run | Host-specific boundaries |
| --- | --- | --- |
| Ubuntu CI (`ubuntu-latest`, Python 3.11 & 3.12) | `bash scripts/check` (full `pytest`, `python -m build`, `scripts/verify-wheel.py`, `sphinx -W`) | Runs POSIX-only tests (`fcntl.flock` interop, `SIGINT` queue cancellation, `os.mkfifo`, `umask=0o077` build modes, strict POSIX `0755`/symlink archive checks). |
| Windows CI (`windows-latest`, Python 3.12) | Native import without `fcntl`, real Win32 locking (`LockFileEx`) + Job Object process-tree + Windows paths/state tests, full applicable `pytest -rs`, `python -m build`, clean installed wheel + isolated synthetic E2E CLI smoke (`scripts/verify-wheel.py`), static plugin check (`scripts/check-plugins.py --manifests-only`), `sphinx -W` | Skips only 4 genuinely POSIX-kernel-only tests (POSIX `SIGINT`, POSIX unlink-before-close handle check, `os.mkfifo`, and POSIX `umask=0o077`; `is_link_or_junction` supports directory junctions on both Windows Python 3.11 via `os.lstat` reparse tags and 3.12+ via `Path.is_junction`). |
| Developer host / AGCoord gate (`no_overflow = true`) | Authoritative `agc land` running `scripts/check`; optional `scripts/check-plugins.py` (live `claude`/`agy` CLIs) and `scripts/check-skills.py` (network-enabled third-party `skills` CLI) | Live `claude`/`agy` plugin CLI validation and optional third-party `skills` CLI smoke require host-installed tools and are not run on hosted CI runners. |
| Read the Docs | `sphinx -W` via `.readthedocs.yaml` | Verifies hosted documentation builds cleanly from the repository. |
